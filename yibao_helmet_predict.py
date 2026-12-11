# -*- coding: utf-8 -*-
"""
指针仪表读数脚本（按表型自动配置）
==================================
基于 YOLO 分割模型的推理 + 角度提取 + 读数换算。

自动配置逻辑：
    1. 检测表型类别（Temp / MPa / △P 等）→ 确定仪表大类；
    2. 统计主刻度（tick_main）数量 → 区分同大类下的不同量程子型号
       （如 MPa：7 个主刻度=0-6，6 个=0-0.25，5 个=0-1.6）；
    3. 用刻度点的角度自动求零刻度/满刻度角度（最大间隙法），
       不再需要手动指定 --zero-deg/--full-deg。

用法：
    python yibao_helmet_predict.py --model best.pt --dir "" --image test.jpg
    python yibao_helmet_predict.py --model best.pt --dir "" --image test.jpg --debug
    python yibao_helmet_predict.py --model best.pt --dir 图片文件夹     # 批量处理
    python yibao_helmet_predict.py --selftest          # 算法自检（无需图片）

注意：脚本内配置了 RUN_DIR 批量文件夹，命令行跑单张时需加 --dir "" 覆盖；
或修改脚本顶部 RUN_DIR / RUN_IMAGE 后直接点 Run 运行。

CLI 参数（--min/--max/--zero-deg/--full-deg/--tip）仍然可用，
显式传入时覆盖自动配置。
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 表型配置（纯 YOLO 版，无 OCR 依赖）
# 两种条目:
#   1) 大类条目(带 subtypes): 按检测类别 + 主刻度数匹配量程子型号,
#      同刻度数多个子型号时取第一个并告警, 建议用 --min/--max 显式指定;
#   2) 子型号直查条目(无 subtypes): 标注细化后由 YOLO 直接分出量程
#     （如 MPa_6 / MPa_025 / MPa_1.6）, 推荐新数据集使用。
# tip: auto=投票(细针尖假设); thin=窄端为针尖; wide=宽端为针尖; far/near=圆心远/近端
# ---------------------------------------------------------------------------
GAUGE_CONFIG = {
    "MPa": {
        "unit": "MPa", "tip": "auto",
        "subtypes": [
            {"ticks": 7, "min": 0.0, "max": 6.0},
            {"ticks": 6, "min": 0.0, "max": 0.25},
            {"ticks": 5, "min": 0.0, "max": 1.6},
        ],
    },
    "Temp": {
        "unit": "℃", "tip": "auto",
        "subtypes": [
            {"ticks": 16, "min": 0.0, "max": 150.0},
            {"ticks": 6, "min": 0.0, "max": 100.0},
            {"ticks": 6, "min": 0.0, "max": 150.0},   # 数字刻度 0/30/.../150 的变体
        ],
    },
    "△P": {
        "unit": "MPa", "tip": "thin",   # 该表为细针尖+宽尾锤
        "subtypes": [
            {"ticks": 6, "min": 0.0, "max": 0.1},
        ],
    },
    "ex-A": {
        "unit": "A", "tip": "thin",     # 方形表: 旋钮根部宽、针尖窄; 7刻度 0-600A
        "subtypes": [
            {"ticks": 7, "min": 0.0, "max": 600.0,
             "missing_end": "high"},   # 600 端刻度靠近窗沿易漏检, 直接假定缺高端
        ],
    },
    # ---- 量程子型号直查（YOLO 直接分类，无需刻度数匹配）----
    "MPa_6":    {"unit": "MPa", "tip": "auto", "ticks": 7, "min": 0.0, "max": 6.0},
    "MPa_025":  {"unit": "MPa", "tip": "auto", "ticks": 6, "min": 0.0, "max": 0.25},
    "MPa_1.6":  {"unit": "MPa", "tip": "auto", "ticks": 5, "min": 0.0, "max": 1.6},
    "Temp_150": {"unit": "℃", "tip": "auto", "ticks": 16, "min": 0.0, "max": 150.0},
    "Temp_100": {"unit": "℃", "tip": "auto", "ticks": 6,  "min": 0.0, "max": 100.0},
    "dP_01":    {"unit": "MPa", "tip": "thin", "ticks": 6,  "min": 0.0, "max": 0.1},
    "exA_600":  {"unit": "A", "tip": "thin", "ticks": 7, "min": 0.0, "max": 600.0,
                 "missing_end": "high"},
}

# 表型类别名 = 配置键全集（大类 + 子型号直查条目）
GAUGE_TYPE_NAMES = list(GAUGE_CONFIG)


# 劳保用品类别（按名称匹配模型输出）；helmet 用更低阈值减少漏报
PPE_NAMES = {"helmet": "安全帽", "vest": "反光背心", "gloves": "手套"}

COLOR_HELMET = (0, 140, 255)     # 橙: 安全帽
COLOR_PERSON_OK = (0, 180, 0)    # 绿: 已佩戴
COLOR_PERSON_NO = (0, 0, 255)    # 红: 未佩戴

# 模型缓存：批量模式下避免每张图重复加载
_MODEL_CACHE = {}


def make_out_path(image, out=None, suffix="_result"):
    """结果图输出路径: 默认存到图片所在目录下的 result/ 子文件夹。"""
    if out:
        return Path(out)
    res_dir = Path(image).parent / "result"
    res_dir.mkdir(exist_ok=True)
    return res_dir / (Path(image).stem + f"{suffix}.jpg")

# ---------------------------------------------------------------------------
# ★ 点 Run 直接运行的配置（不传命令行参数时生效；命令行传参优先）
#   批量处理填 RUN_DIR，单张图片填 RUN_IMAGE，二选一（RUN_DIR 优先）
# ---------------------------------------------------------------------------
RUN_MODEL = "best.pt"          # 模型路径
RUN_DIR = r"D:\YLN\hat_yibiao\yibiao_hat_testimg"  # 批量：图片文件夹，如 r"D:\test\gauges"
RUN_IMAGE = r""                # 单张：图片路径，如 r"D:\test\gauge01.jpg"


# ---------------------------------------------------------------------------
# 角度提取与方向消歧
# ---------------------------------------------------------------------------

def mask_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return np.stack([xs, ys], axis=1).astype(np.float64)


def pca_axis(pts: np.ndarray):
    centroid = pts.mean(axis=0)
    cov = np.cov((pts - centroid).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, np.argmax(eigvals)]
    return v / np.linalg.norm(v), centroid


def endpoints(pts: np.ndarray, v: np.ndarray):
    proj = pts @ v
    lo, hi = np.percentile(proj, [8, 92])
    return pts[proj >= hi], pts[proj <= lo]   # head, tail


def cluster_width(cluster: np.ndarray, v: np.ndarray) -> float:
    if len(cluster) < 2:
        return 0.0
    perp = np.array([-v[1], v[0]])
    w = cluster @ perp
    return float(w.max() - w.min())


def decide_tip(mask: np.ndarray, center=None, tip_mode="auto", debug=False):
    """从指针掩码确定针尖方向。tip_mode: auto/thin/wide/far/near。"""
    pts = mask_points(mask)
    v, centroid = pca_axis(pts)
    head_pts, tail_pts = endpoints(pts, v)
    head_center = head_pts.mean(axis=0)
    tail_center = tail_pts.mean(axis=0)

    votes = {}
    w_head = cluster_width(head_pts, v)
    w_tail = cluster_width(tail_pts, v)
    votes["width"] = ("head" if w_head <= w_tail else "tail", abs(w_tail - w_head))
    if center is not None:
        c = np.asarray(center, dtype=np.float64)
        d_head = np.linalg.norm(head_center - c)
        d_tail = np.linalg.norm(tail_center - c)
        votes["center"] = ("head" if d_head >= d_tail else "tail",
                           abs(d_head - d_tail))

    if tip_mode == "thin":
        tip_side = "head" if w_head <= w_tail else "tail"
        confidence = "forced(thin)"
    elif tip_mode == "wide":
        tip_side = "head" if w_head >= w_tail else "tail"
        confidence = "forced(wide)"
    elif tip_mode == "far":
        if center is None:
            raise ValueError("tip_mode=far 需要圆心")
        tip_side = votes["center"][0]
        confidence = "forced(far)"
    elif tip_mode == "near":
        if center is None:
            raise ValueError("tip_mode=near 需要圆心")
        tip_side = "head" if votes["center"][0] == "tail" else "tail"
        confidence = "forced(near)"
    else:
        tip_side = votes["width"][0]
        agree = (center is None) or (votes["center"][0] == tip_side)
        if center is not None and not agree:
            tip_side = votes["center"][0]
            confidence = "low (width/center conflict)"
        else:
            confidence = "high" if agree else "medium"

    tip = head_center if tip_side == "head" else tail_center
    root = tail_center if tip_side == "head" else head_center
    # 角度原点用根部端点（近似轴心），而不是掩码质心——
    # 粗旋钮/宽尾锤会拉偏质心，导致角度系统性偏移
    vec = tip - root
    angle_deg = math.degrees(math.atan2(vec[1], vec[0])) % 360.0
    result = {"angle_deg": angle_deg, "tip": tip, "root": root,
              "centroid": centroid,
              "votes": votes, "confidence": confidence}
    if debug:
        print(f"    [debug] votes={votes}, tip_mode={tip_mode}, "
              f"tip_side={tip_side}, conf={confidence}")
    return result


# ---------------------------------------------------------------------------
# 颜色精修：粗定位掩码 -> 按暗色收紧到针体
# ---------------------------------------------------------------------------

def refine_mask_by_color(img, mask, debug=False):
    """
    在分割掩码 ROI 内用 Otsu 阈值提取暗色像素（针体黑、表盘米白），
    剔除碎连通域后返回收紧掩码。
    暗色像素过少时回退原掩码。
    返回 (refined_mask, 是否收紧成功)。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vals = gray[mask > 0]
    if len(vals) < 50:
        return mask, False
    otsu_thr, _ = cv2.threshold(
        vals.reshape(-1, 1).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(min(max(otsu_thr, 60), 130))   # 钳位防止阈值跑偏
    refined = ((gray < thr).astype(np.uint8)) & mask.astype(np.uint8)

    # 连通域清理：去掉碎屑（刻度数字、噪点），保留主体
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        refined.astype(np.uint8), 8)
    if num <= 1:
        return mask, False
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = areas.max()
    keep = np.zeros_like(refined)
    min_area = max(15, int(max_area * 0.08))
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 1
    if keep.sum() < max(30, mask.sum() * 0.01):
        return mask, False
    if debug:
        print(f"    [debug] 颜色精修: thr={thr}, "
              f"原掩码 {int(mask.sum())}px -> 收紧 {int(keep.sum())}px")
    return keep.astype(np.uint8), True


# ---------------------------------------------------------------------------
# 圆拟合与刻度弧
# ---------------------------------------------------------------------------

def fit_circle(pts: np.ndarray):
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], axis=1)
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    return (cx, cy), math.sqrt(max(c + cx ** 2 + cy ** 2, 0))


def robust_circle_from_ticks(pts: np.ndarray, debug=False):
    """带离群剔除的圆拟合。返回 (center, r, 有效刻度点)。"""
    pts = np.asarray(pts, dtype=np.float64)
    med = np.median(pts, axis=0)
    d_med = np.linalg.norm(pts - med, axis=1)
    thr = np.percentile(d_med, 60) * 2.0 + 30.0
    pts = pts[d_med <= thr]
    if debug:
        print(f"    [debug] 聚类后刻度点数={len(pts)}")

    center, r = fit_circle(pts)
    for _ in range(3):
        resid = np.abs(np.linalg.norm(pts - np.array(center), axis=1) - r)
        tol = max(0.12 * r, 12.0)
        keep = resid <= tol
        if keep.sum() < 3 or keep.all():
            break
        pts = pts[keep]
        center, r = fit_circle(pts)
    return center, r, pts


def scale_arc(pts: np.ndarray, center, debug=False):
    """
    由刻度点角度求刻度弧：排序后找最大间隙，间隙后第一个刻度为零刻度侧，
    间隙前最后一个为满刻度侧。
    返回 (zero_deg, full_deg, span_deg)。
    """
    c = np.asarray(center, dtype=np.float64)
    ang = np.degrees(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])) % 360.0
    a = np.sort(ang)
    n = len(a)
    gaps = [(a[(i + 1) % n] - a[i]) % 360.0 for i in range(n)]
    if debug:
        print(f"    [debug] 刻度角度={np.round(a, 1).tolist()}")
        print(f"    [debug] 相邻间隙={np.round(gaps, 1).tolist()}")
    i_max = int(np.argmax(gaps))
    zero_deg = float(a[(i_max + 1) % n])
    full_deg = float(a[i_max])
    span = (full_deg - zero_deg) % 360.0
    return zero_deg, full_deg, span


def matched_positions(arc_angles, theta0, delta, n_expected):
    """返回长度 n_expected 的布尔列表: 每个网格位置是否有实测角度。"""
    a = np.asarray(arc_angles, dtype=np.float64)
    grid = theta0 + np.arange(n_expected) * delta
    tol = 0.35 * delta
    return [bool(np.any(np.abs(a - g) <= tol)) for g in grid]


def uniform_arc_grid(arc_angles, n_expected):
    """网格搜索的均匀刻度弧拟合, 抗重复检测/杂点/漏检。
    对每个候选 (theta0, delta): 实测角度配到最近网格点, 偏差超过
    0.35*delta 截断(杂点不污染代价)。缺失的网格位置不产生代价。
    返回并列最优解列表 [(cost, theta0, delta)], 供缺失端消歧。"""
    a = np.sort(np.asarray(arc_angles, dtype=np.float64))
    if len(a) < 2:
        return []
    delta_c = (a[-1] - a[0]) / max(n_expected - 1, 1)
    idx = np.arange(n_expected)
    sols = {}
    for delta in np.linspace(0.6, 1.6, 101) * max(delta_c, 1e-6):
        tol = 0.35 * delta
        for anchor in a:
            for i0 in range(n_expected):
                theta0 = anchor - i0 * delta
                grid = theta0 + idx * delta
                d = np.abs(a[:, None] - grid[None, :]).min(axis=1)
                cost = float(np.minimum(d, tol).sum())
                key = (round(float(theta0), 1), round(float(delta), 2))
                if key not in sols or cost < sols[key]:
                    sols[key] = cost
    best_cost = min(sols.values())
    eps = max(0.5, best_cost * 0.05)
    ties = [(c, t, d) for (t, d), c in sols.items() if c <= best_cost + eps]
    return sorted(ties, key=lambda s: s[0])


def pick_arc_solution(ties, arc_angles, n_expected, prefer=None,
                      labels=None, vmin=0.0, vmax=1.0):
    """并列最优解消歧: 先取缺失最少, 再按数值标签 > 缺失端偏好 > 默认高端。
    返回 (theta0, delta, missing_indices, 决策说明)。"""
    step = (vmax - vmin) / (n_expected - 1)
    enriched = []
    for cost, theta0, delta in ties:
        has = matched_positions(arc_angles, theta0, delta, n_expected)
        missing = [i for i, h in enumerate(has) if not h]
        enriched.append({"cost": cost, "theta0": theta0, "delta": delta,
                         "missing": missing})
    min_miss = min(len(e["missing"]) for e in enriched)
    enriched = [e for e in enriched if len(e["missing"]) == min_miss]
    if labels:
        best, best_err = None, None
        for e in enriched:
            err = 0.0
            for v, ang, _c in labels:
                k = (v - vmin) / step
                pred = (e["theta0"] + k * e["delta"]) % 360.0
                err += abs((ang - pred + 180.0) % 360.0 - 180.0)
            if best_err is None or err < best_err:
                best, best_err = e, err
        e = best
        return (e["theta0"], e["delta"], e["missing"],
                f"数值标签定位（标签角度误差={best_err:.1f}°）")
    if prefer == "high":
        e = max(enriched, key=lambda x: sum(x["missing"]))
        return (e["theta0"], e["delta"], e["missing"],
                "按表型配置缺高端")
    if prefer == "low":
        e = min(enriched, key=lambda x: sum(x["missing"]))
        return (e["theta0"], e["delta"], e["missing"],
                "按表型配置缺低端")
    e = max(enriched, key=lambda x: sum(x["missing"]))
    return (e["theta0"], e["delta"], e["missing"],
            "警告: 数值标签不可用，无法确认缺失刻度端，"
            "按缺高端处理，请核对结果。")


def angle_to_reading(angle_deg, zero_deg, full_deg, vmin, vmax):
    """角度 → 读数。略超量程两端时回绕并钳位，严重偏离返回 None。"""
    span = (full_deg - zero_deg) % 360.0
    rel = (angle_deg - zero_deg) % 360.0
    if span == 0:
        raise ValueError("zero_deg 与 full_deg 相同")
    if rel > span and (rel - 360.0) > -0.15 * span:
        rel = rel - 360.0
    ratio = rel / span
    if ratio < -0.15 or ratio > 1.15:
        return None, ratio
    return vmin + (vmax - vmin) * min(max(ratio, 0.0), 1.0), ratio


# ---------------------------------------------------------------------------
# 表型/子型号解析
# ---------------------------------------------------------------------------

def find_class_id(names, keywords):
    for cid, name in names.items():
        low = str(name).lower()
        if any(k in low for k in keywords):
            return cid
    return None


def resolve_gauge_type(model_names, cls_ids, xyxy, confs, center, radius,
                       type_ids, debug=False):
    """
    在检出的表型类别里选与表盘圆重合度最高的一个。
    返回 (类别名, 置信度) 或 None。
    """
    if center is None:
        return None
    c = np.asarray(center, dtype=np.float64)
    candidates = []
    for i, cid in enumerate(cls_ids):
        if cid not in type_ids:
            continue
        x1, y1, x2, y2 = xyxy[i]
        box_c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        d = np.linalg.norm(box_c - c)
        if d < 1.2 * radius:   # 表型框中心应在表盘附近
            candidates.append((model_names[cid], float(confs[i]), d))
    if not candidates:
        return None
    candidates.sort(key=lambda x: -x[1])
    if debug and len(candidates) > 1:
        print(f"    [debug] 表型候选: {[(n, round(f, 3)) for n, f, _ in candidates]}"
              f" -> 选 {candidates[0][0]}")
    return candidates[0][0], candidates[0][1]


def resolve_subtype(type_name, n_ticks, debug=False):
    """
    按表型 + 主刻度数匹配子型号。
    返回 (status, subtype 或候选列表, unit, tip_mode, 警告列表)；
    status: unique / ambiguous / nearest / none。
    """
    warns = []
    cfg = GAUGE_CONFIG.get(type_name)
    if cfg is None:
        warns.append(f"配置里没有表型 {type_name}，无法自动确定量程。")
        return "none", None, None, None, warns

    if "subtypes" not in cfg:
        # 子型号直查条目: YOLO 已直接分出量程
        sub = {"ticks": cfg["ticks"], "min": cfg["min"], "max": cfg["max"]}
        if "missing_end" in cfg:
            sub["missing_end"] = cfg["missing_end"]
        if cfg["ticks"] != n_ticks:
            warns.append(f"{type_name} 标称 {cfg['ticks']} 个主刻度，"
                         f"实测 {n_ticks} 个，存在刻度漏检/误检，结果仅供参考。")
        return "unique", sub, cfg["unit"], cfg.get("tip", "auto"), warns

    exact = [s for s in cfg["subtypes"] if s["ticks"] == n_ticks]
    if len(exact) > 1:
        warns.append(f"{type_name} 有 {len(exact)} 个量程子型号同为 {n_ticks} 个主刻度"
                     f"（{[s['max'] for s in exact]}），无法自动区分，"
                     f"建议标注细分为子型号类别或用 --min/--max 显式指定。")
        return "ambiguous", exact, cfg["unit"], cfg.get("tip", "auto"), warns
    if len(exact) == 1:
        return "unique", exact[0], cfg["unit"], cfg.get("tip", "auto"), warns

    near = [s for s in cfg["subtypes"] if abs(s["ticks"] - n_ticks) <= 1]
    if len(near) == 1:
        warns.append(f"检出 {n_ticks} 个主刻度，最接近的 {type_name} 子型号为"
                     f" 0-{near[0]['max']}（{near[0]['ticks']} 个刻度），"
                     f"存在刻度漏检/误检，结果仅供参考。")
        return "nearest", near[0], cfg["unit"], cfg.get("tip", "auto"), warns
    warns.append(f"{type_name} 检出 {n_ticks} 个主刻度，"
                 f"无法匹配任何子型号（配置: "
                 f"{[s['ticks'] for s in cfg['subtypes']]}）。")
    return "none", None, cfg["unit"], cfg.get("tip", "auto"), warns


def _draw_label(img, text, x1, y1, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(y1 - 6, th + 8)
    cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
    cv2.putText(img, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)


def detect_ppe(img, cls_ids, boxes, names, debug=False):
    """提取 helmet/person 检出，判断每个人是否佩戴安全帽并画框。
    返回 (person_rows, helmet_rows)；person_rows 含 wearing 标记。"""
    persons, helmets = [], []
    if boxes is None or len(cls_ids) == 0:
        return persons, helmets
    xyxy_all = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    for i, cid in enumerate(cls_ids):
        name = str(names[cid])
        xyxy = tuple(float(v) for v in xyxy_all[i])
        if name == "helmet":
            helmets.append({"conf": float(confs[i]), "xyxy": xyxy})
        elif name == "person":
            persons.append({"conf": float(confs[i]), "xyxy": xyxy,
                            "wearing": False, "helmet": None})
    # 判断: helmet 框中心落在 person 框上部 35% 且水平重叠 -> 候选配对
    # 一对一匹配: 全局贪心——按 (helmet conf - 水平偏移惩罚) 从优到劣配对人帽
    pairs = []
    for pi, p in enumerate(persons):
        px1, py1, px2, py2 = p["xyxy"]
        pw, ph = px2 - px1, py2 - py1
        pcx = (px1 + px2) / 2
        for hi, hb in enumerate(helmets):
            hx1, hy1, hx2, hy2 = hb["xyxy"]
            hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
            if ((px1 - 0.15 * pw) <= hcx <= (px2 + 0.15 * pw)
                    and (py1 - 0.2 * ph) <= hcy <= (py1 + 0.35 * ph)):
                off = abs(hcx - pcx) / max(pw, 1.0)   # 帽心偏离人体中线程度
                pairs.append((hb["conf"] - off, pi, hi))
    used_p, used_h = set(), set()
    for _score, pi, hi in sorted(pairs, key=lambda x: -x[0]):
        if pi in used_p or hi in used_h:
            continue
        used_p.add(pi)
        used_h.add(hi)
        persons[pi]["wearing"] = True
        persons[pi]["helmet"] = helmets[hi]
    for hb in helmets:
        x1, y1, x2, y2 = [int(round(v)) for v in hb["xyxy"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_HELMET, 2)
        _draw_label(img, f"helmet {hb['conf']:.2f}", x1, y1, COLOR_HELMET)
    for p in persons:
        x1, y1, x2, y2 = [int(round(v)) for v in p["xyxy"]]
        color = COLOR_PERSON_OK if p["wearing"] else COLOR_PERSON_NO
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = (f"person OK {p['conf']:.2f}" if p["wearing"]
                else f"person NO-HELMET {p['conf']:.2f}")
        _draw_label(img, text, x1, y1, color)
    return persons, helmets


def read_gauge(img, gi, center, radius, tick_pts_kept, all_ptr,
               boxes, cls_ids, type_ids, model, args, label_y):
    """单表读数: 表型→量程→指针过滤→刻度弧→角度→读数。成功返回 True。
    gi 为区域序号（单表时传 None，不打印前缀）。"""
    tag = f"[表{gi}] " if gi is not None else ""
    c = np.asarray(center, dtype=np.float64)
    cv2.circle(img, tuple(np.round(center).astype(int)), 6, (0, 255, 0), -1)
    cv2.circle(img, tuple(np.round(center).astype(int)), 10, (0, 255, 0), 2)

    # ---- 表型 + 子型号 → 量程配置 ----
    gt = resolve_gauge_type(model.names, cls_ids,
                            boxes.xyxy.cpu().numpy(),
                            boxes.conf.cpu().numpy(),
                            center, radius, type_ids, debug=args.debug)
    n_ticks = len(tick_pts_kept)
    subtype = unit = tip_cfg = None
    if gt is not None:
        print(f"{tag}表型判定: {gt[0]} (conf={gt[1]:.3f}), 主刻度数={n_ticks}")
        status, subtype, unit, tip_cfg, warns = resolve_subtype(
            gt[0], n_ticks, debug=args.debug)
        for wmsg in warns:
            print(f"警告: {wmsg}")
        if status == "ambiguous":
            print(f"警告: 无法区分 {[s['max'] for s in subtype]}，"
                  f"暂取 0-{subtype[0]['max']}，请人工确认或用 --max 指定。")
            subtype = subtype[0]
        elif status == "none":
            subtype = None
    else:
        print(f"{tag}警告: 未检出表型类别（Temp/MPa/△P），无法自动匹配量程。")

    # 参数解析: CLI 显式值 > 自动配置 > 报错
    vmin = args.min if args.min is not None else (subtype["min"] if subtype else None)
    vmax = args.max if args.max is not None else (subtype["max"] if subtype else None)
    tip_mode = args.tip if args.tip else (tip_cfg or "auto")

    zero_deg = full_deg = None
    if args.zero_deg is not None and args.full_deg is not None:
        zero_deg, full_deg = args.zero_deg, args.full_deg
    if vmin is None or vmax is None:
        print(f"{tag}无法确定量程，请用 --min/--max 显式指定。")
        return False
    print(f"{tag}量程: {vmin} ~ {vmax} {unit or ''} | 针尖模式: {tip_mode}")

    # ---- 指针候选过滤（本表圆心附近）----
    candidates = []
    for cand in all_ptr:
        pts = mask_points(cand["mask"])
        d_centroid = np.linalg.norm(pts.mean(axis=0) - c)
        d_min = np.min(np.linalg.norm(pts - c, axis=1))
        if d_centroid < 0.5 * radius and d_min < 0.35 * radius:
            candidates.append(cand)
        elif args.debug:
            print(f"{tag}    [debug] 排除误检指针 conf={cand['conf']:.3f} "
                  f"centroid_d={d_centroid:.0f}px min_d={d_min:.0f}px")

    # 去重
    candidates.sort(key=lambda x: -x["conf"])
    deduped = []
    for cand in candidates:
        dup = False
        for k in deduped:
            inter = np.logical_and(cand["mask"], k["mask"]).sum()
            union = np.logical_or(cand["mask"], k["mask"]).sum()
            if union > 0 and inter / union > 0.5:
                dup = True
                break
        if not dup:
            deduped.append(cand)
    candidates = deduped

    if len(candidates) == 0:
        print(f"{tag}未可靠检测到指针（检出项均被几何校验排除或无检出）。")
        return False

    # ---- 预处理: 先对每个候选算针尖方向（含可选颜色精修），
    #      再用根部端点（近似轴心）重算刻度弧原点 ----
    for pi, cand in enumerate(candidates):
        if args.refine:
            rmask, ok = refine_mask_by_color(img, cand["mask"],
                                             debug=args.debug)
        else:
            rmask, ok = cand["mask"], False
        cand["rmask"] = rmask
        cand["refined_ok"] = ok
        cand["r"] = decide_tip(rmask, center=center, tip_mode=tip_mode,
                               debug=args.debug)
        if args.debug:
            print(f"{tag}    [debug] 指针#{pi}-root="
                  f"({cand['r']['root'][0]:.1f},{cand['r']['root'][1]:.1f}) "
                  f"tip=({cand['r']['tip'][0]:.1f},{cand['r']['tip'][1]:.1f})")

    if args.zero_deg is not None and args.full_deg is not None:
        pass
    else:
        # 刻度弧原点自动选择: 刻度圆心 vs 针根。
        # 网格搜索均匀刻度弧, 拟合代价更小的原点更接近真轴心。
        n_exp = subtype["ticks"] if subtype else len(tick_pts_kept)
        origins = [("刻度圆心", np.asarray(center, dtype=np.float64)),
                   ("针根", np.asarray(candidates[0]["r"]["root"],
                                       dtype=np.float64))]
        arc_cands = []
        for name, org in origins:
            z0, f0, sp0 = scale_arc(tick_pts_kept, org)
            ang_all = np.degrees(np.arctan2(
                tick_pts_kept[:, 1] - org[1],
                tick_pts_kept[:, 0] - org[0])) % 360.0
            rel = np.sort((ang_all - z0) % 360.0)
            rel = rel[rel <= sp0 + 2.0]
            arc_ang = np.sort(z0 + rel)
            ties = uniform_arc_grid(arc_ang, n_exp)
            if not ties:
                continue
            arc_cands.append({"name": name, "org": org, "arc": arc_ang,
                              "ties": ties, "cost": ties[0][0]})
            if args.debug:
                print(f"{tag}    [debug] 原点={name} ({org[0]:.1f},{org[1]:.1f}): "
                      f"角度={np.round(arc_ang, 1).tolist()}, "
                      f"最优代价={ties[0][0]:.1f}°, 并列解数={len(ties)}")
        if not arc_cands:
            print(f"{tag}刻度弧拟合失败（刻度角度不足）。")
            return False
        chosen = min(arc_cands, key=lambda c: c["cost"])
        pivot = chosen["org"]
        print(f"{tag}刻度弧原点: {chosen['name']} ({pivot[0]:.1f},{pivot[1]:.1f}), "
              f"拟合代价={chosen['cost']:.1f}°")
        prefer = subtype.get("missing_end") if subtype else None
        theta0, delta, missing, how = pick_arc_solution(
            chosen["ties"], chosen["arc"], n_exp, prefer=prefer,
            labels=None, vmin=vmin, vmax=vmax)
        if missing and prefer is None and len(chosen["ties"]) > 1:
            how = ("警告: 存在缺失刻度且无法确认缺失端，"
                   "按缺高端处理，请核对结果。")
        elif not missing:
            how = "刻度齐全，无需消歧"
        zero_deg = theta0 % 360.0
        full_deg = (theta0 + (n_exp - 1) * delta) % 360.0
        span = (full_deg - zero_deg) % 360.0
        m = n_exp - len(missing)
        miss_txt = ""
        if missing:
            vals = [f"{vmin + (vmax - vmin) * i / (n_exp - 1):g}"
                    for i in missing]
            miss_txt = f", 缺失刻度={','.join(vals)}"
        print(f"{tag}刻度弧(网格拟合): 有效刻度 {m}/{n_exp}, 间隔={delta:.1f}°, "
              f"零刻度={zero_deg:.1f}°, 满刻度={full_deg:.1f}°, "
              f"跨度={span:.1f}°{miss_txt}")
        print(f"{tag}缺失端决策: {how}")
        cv2.circle(img, tuple(np.round(pivot).astype(int)), 5, (0, 200, 0), -1)

    out_rows = []
    # cv2.putText 不支持非 ASCII，图上标签用 ASCII 显示名（控制台输出不受影响）
    DISPLAY_NAME = {"△P": "dP", "Temp": "Temp", "MPa": "MPa"}
    DISPLAY_UNIT = {"℃": "C", "MPa": "MPa"}
    type_disp = DISPLAY_NAME.get(gt[0], gt[0]) if gt else "?"
    unit_disp = DISPLAY_UNIT.get(unit, unit or "")
    label_lines = [f"type={type_disp} range={vmin}~{vmax}{unit_disp}"]
    for n, cand in enumerate(candidates):
        r = cand["r"]
        rmask = cand["rmask"]
        reading, ratio = angle_to_reading(r["angle_deg"], zero_deg, full_deg,
                                          vmin, vmax)
        row = {"id": n, "angle": r["angle_deg"], "ratio": ratio,
               "reading": reading, "confidence": r["confidence"],
               "det_conf": cand["conf"], "tip": r["tip"]}
        out_rows.append(row)

        # 指针不做图上可视化，读数仅体现在右上角文字中
        pass

        label_lines.append(
            f"#{n} angle={r['angle_deg']:.1f} "
            f"read={'NA' if reading is None else f'{reading:.3f}'}"
            f"{unit_disp}")

    # 结果文字画在图片右上角（白底蓝字），多表时按区域依次向下排列
    font = cv2.FONT_HERSHEY_SIMPLEX
    h_img, w_img = img.shape[:2]
    y0 = label_y[0]
    for line in label_lines:
        (tw, th), _ = cv2.getTextSize(line, font, 0.7, 2)
        x = w_img - tw - 16
        cv2.rectangle(img, (x - 8, y0 - th - 8), (w_img - 8, y0 + 8),
                      (255, 255, 255), -1)
        cv2.putText(img, line, (x, y0), font, 0.7, (255, 0, 0), 2)
        y0 += th + 22
    label_y[0] = y0 + 12

    print(f"\n===== {tag}检测结果 =====")
    for row in out_rows:
        rd = ("方向异常/超量程" if row["reading"] is None
              else f"{row['reading']:.3f} {unit or ''}")
        print(f"{tag}指针 #{row['id']}: 角度={row['angle']:.1f}°, "
              f"比例={row['ratio']:.3f}, 读数={rd}, 置信={row['confidence']}, "
              f"检出conf={row['det_conf']:.3f}")
    return True


def collect_gauge_parts(img, boxes, cls_ids, masks, pointer_cls, tick_cls):
    """在图上原地叠加刻度掩码(黄色)，收集刻度中心点和指针候选掩码。
    返回 (tick_pts, all_ptr)。"""
    h, w = img.shape[:2]
    tick_pts = []
    if tick_cls is not None and masks is not None:
        overlay = img.copy()
        for ti in np.where(cls_ids == tick_cls)[0]:
            m = masks.data[ti].cpu().numpy()
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            overlay[m > 0.5] = (0, 255, 255)   # 主刻度掩码: 黄色
            ys, xs = np.where(m > 0.5)
            if len(xs) > 0:
                tick_pts.append([xs.mean(), ys.mean()])
        img[:] = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
    all_ptr = []
    if pointer_cls is not None:
        for i in np.where(cls_ids == pointer_cls)[0]:
            if masks is not None:
                m = masks.data[i].cpu().numpy()
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (m > 0.5).astype(np.uint8)
            else:
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                mask = np.zeros((h, w), np.uint8)
                mask[y1:y2, x1:x2] = 1
            all_ptr.append({"idx": int(i), "mask": mask, "rmask": None,
                            "refined_ok": False,
                            "conf": float(boxes.conf[i].cpu().numpy())})
    return tick_pts, all_ptr


def crop_and_read(model, device, img, gi, bc, rr,
                  pointer_cls, tick_cls, type_ids, args):
    """裁剪 bc/rr 区域二次推理并读数，成功则贴回原图并返回 True。
    推理尺寸按裁剪块大小动态限制（最多放大 2 倍），避免尺度失配。"""
    h, w = img.shape[:2]
    side = int(max(rr * 3.0, 160))   # 边距加大，保留表壳/管道上下文
    x1 = min(max(int(bc[0] - side // 2), 0), max(w - side, 0))
    y1 = min(max(int(bc[1] - side // 2), 0), max(h - side, 0))
    x2, y2 = min(x1 + side, w), min(y1 + side, h)
    crop = img[y1:y2, x1:x2].copy()
    # 动态推理尺寸: 小裁剪块最多放大 1.5 倍（32 对齐），防止尺度失配
    crop_side = max(crop.shape[:2])
    dyn_imgsz = min(args.imgsz,
                    max(320, ((int(crop_side * 1.5) + 31) // 32) * 32))
    cres = model.predict(source=crop, conf=args.conf, imgsz=dyn_imgsz,
                         verbose=False, device=device)[0]
    cboxes = cres.boxes
    ccls = (cboxes.cls.cpu().numpy().astype(int)
            if cboxes is not None else np.array([]))
    tick_pts, all_ptr = collect_gauge_parts(crop, cboxes, ccls, cres.masks,
                                            pointer_cls, tick_cls)
    if len(tick_pts) < 3:
        print(f"[表{gi}] 裁剪区域内主刻度不足 3 个。")
        return False
    pts_sel = np.array(tick_pts, dtype=np.float64)
    center, radius, tick_pts_kept = robust_circle_from_ticks(
        pts_sel, debug=args.debug)
    print(f"[表{gi}] 裁剪块 {crop.shape[1]}x{crop.shape[0]}, "
          f"二次推理尺寸 {dyn_imgsz}")
    print(f"[表{gi}] 刻度圆拟合(裁剪): {len(pts_sel)} 个主刻度"
          f"(有效 {len(tick_pts_kept)}) -> "
          f"圆心=({center[0]:.1f},{center[1]:.1f}), 半径={radius:.1f}px")
    if not read_gauge(crop, gi, center, radius, tick_pts_kept, all_ptr,
                      cboxes, ccls, type_ids, model, args, [34]):
        return False
    img[y1:y2, x1:x2] = crop   # 还原: 画完结果的裁剪块贴回原图
    return True


def split_circle_group(pts, debug=False):
    """从刻度点集里拟合一个圆，返回 (center, radius, 圆上点的布尔掩码)。
    用于从混合刻度里分离出一张表。"""
    center, radius, kept = robust_circle_from_ticks(pts, debug=debug)
    resid = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
    tol = max(0.12 * radius, 12.0)
    return center, radius, resid <= tol


# ---------------------------------------------------------------------------
# 推理主流程
# ---------------------------------------------------------------------------
def run_inference(args):
    from ultralytics import YOLO
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    if args.model not in _MODEL_CACHE:
        _MODEL_CACHE[args.model] = YOLO(args.model)
    model = _MODEL_CACHE[args.model]
    print(f"模型类别: {model.names}")
    print(f"YOLO 推理设备: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    pointer_cls = args.pointer_class if args.pointer_class is not None \
        else find_class_id(model.names, ["pointer", "needle", "zhizhen", "jizhen"])
    tick_cls = find_class_id(model.names, ["tick", "scale", "kedu", "tick_main"])
    # 表型类别 id 集合
    type_ids = {cid for cid, name in model.names.items()
                if str(name) in GAUGE_TYPE_NAMES}

    if pointer_cls is None:
        print("警告: 未匹配到指针类别，请用 --pointer-class 指定。")
        print(f"      可选类别: {model.names}")
        sys.exit(2)
    print(f"指针类别 id = {pointer_cls} ({model.names[pointer_cls]})"
          f" | 刻度类别 id = {tick_cls}"
          f" | 表型类别 ids = {sorted(type_ids)}")
    # 分级阈值: 推理用最低阈值，helmet 等劳保类按 --helmet-conf 过滤，
    # 其他类按 --conf 过滤（安全帽漏报比误报严重）
    low_conf = min(args.conf, args.helmet_conf)
    results = model.predict(source=args.image, conf=low_conf,
                            imgsz=args.imgsz, verbose=False, device=device)
    res = results[0]
    img = res.orig_img.copy()
    h, w = img.shape[:2]

    boxes = res.boxes
    cls_ids = boxes.cls.cpu().numpy().astype(int) if boxes is not None else np.array([])
    masks = res.masks

    # 按类别分阈值过滤检出项
    if boxes is not None and len(cls_ids):
        conf_np = boxes.conf.cpu().numpy()
        thr = np.array([args.helmet_conf
                        if str(model.names[c]) in PPE_NAMES else args.conf
                        for c in cls_ids])
        keep_idx = np.where(conf_np >= thr)[0]
        if len(keep_idx) != len(cls_ids):
            idx_t = torch.as_tensor(keep_idx,
                                    dtype=torch.long,
                                    device=boxes.xyxy.device)

            class _BoxesView:
                """过滤后的 boxes 视图（仅 xyxy/conf 两个属性）。"""
                def __init__(self, b, idx):
                    self.xyxy = b.xyxy[idx]
                    self.conf = b.conf[idx]

            class _MasksView:
                def __init__(self, data):
                    self.data = data

            boxes = _BoxesView(boxes, idx_t)
            cls_ids = cls_ids[keep_idx]
            if masks is not None:
                masks = _MasksView(masks.data[idx_t])

    if len(cls_ids):
        summary = {}
        for c in cls_ids:
            summary[model.names[c]] = summary.get(model.names[c], 0) + 1
        print(f"检出汇总: {summary}")

    # ---- 安全帽佩戴判断（person + helmet）----
    person_rows, helmet_rows = detect_ppe(img, cls_ids, boxes, model.names,
                                          debug=args.debug)
    n_wear = sum(1 for p in person_rows if p["wearing"])
    n_no = len(person_rows) - n_wear
    print("\n===== 安全帽佩戴检测 =====")
    for i, p in enumerate(person_rows, 1):
        if p["wearing"]:
            print(f"人员 {i}: 已佩戴安全帽 (person conf={p['conf']:.2f}, "
                  f"helmet conf={p['helmet']['conf']:.2f})")
        else:
            print(f"人员 {i}: 未佩戴安全帽 <<< (person conf={p['conf']:.2f})")
    if person_rows:
        print(f">>> 共 {len(person_rows)} 人: 佩戴 {n_wear}, 未佩戴 {n_no}")
    elif helmet_rows:
        print(f">>> 未检出人员, 但检测到安全帽 × {len(helmet_rows)}"
              "（无法判断佩戴）")
    else:
        print(">>> 未检测到人员")

    # ---- 左上角状态条 ----
    if n_no:
        status_text, status_color = f"{n_wear} OK, {n_no} NO-HELMET", (0, 0, 255)
    elif n_wear:
        status_text, status_color = f"{n_wear} OK", (0, 180, 0)
    else:
        status_text, status_color = "NO PERSON", (128, 128, 128)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(status_text, font, 1.0, 2)
    cv2.rectangle(img, (8, 8), (24 + tw, 24 + th), status_color, -1)
    cv2.putText(img, status_text, (16, 16 + th), font, 1.0,
                (255, 255, 255), 2)

    # ---- 只在检出仪表相关类别时才读数 ----
    gauge_ids = set(type_ids)
    if pointer_cls is not None:
        gauge_ids.add(pointer_cls)
    if tick_cls is not None:
        gauge_ids.add(tick_cls)
    if not any(c in gauge_ids for c in cls_ids):
        print("未检测到仪表，跳过读数。")
        out_path = make_out_path(args.image, args.out)
        cv2.imwrite(str(out_path), img)
        print(f"可视化结果已保存: {out_path.resolve()}")
        sys.exit(0)
    print("检测到仪表，开始读数…")

    # ---- 确定仪表区域: 每个表型框一个区域（近距去重）;
    #      无表型检出则全图当单表处理 ----
    regions = []
    if boxes is not None and len(cls_ids):
        xyxy_all = boxes.xyxy.cpu().numpy()
        for i, cid in enumerate(cls_ids):
            if cid not in type_ids:
                continue
            x1, y1, x2, y2 = xyxy_all[i]
            bc = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            rr = float(max(x2 - x1, y2 - y1)) * 0.75
            if any(np.linalg.norm(bc - r0) < 0.6 * min(rr, r1)
                   for r0, r1 in regions):
                continue   # 同一个表被检出多个表型框，只留一个区域
            regions.append((bc, rr))

    any_ok = False
    label_y = [34]
    # 整图推理的刻度/指针先收集一份（裁剪读数的回退 + 补读漏检的表）
    tick_pts_full, all_ptr_full = collect_gauge_parts(
        img, boxes, cls_ids, masks, pointer_cls, tick_cls)
    if regions:
        print(f"检出 {len(regions)} 个仪表区域，裁剪放大后逐个读数")
        # 刻度归属: 每个刻度只分给归一化距离最近的表，避免邻近表互相抢刻度
        assign = {}
        for p in tick_pts_full:
            pa = np.array(p)
            dmin, kmin = None, None
            for k, (bc, rr) in enumerate(regions):
                d = np.linalg.norm(pa - bc) / rr
                if dmin is None or d < dmin:
                    dmin, kmin = d, k
            if dmin is not None and dmin <= 1.3:
                assign.setdefault(kmin, []).append(p)
        for gi, (bc, rr) in enumerate(regions):
            if crop_and_read(model, device, img, gi, bc, rr,
                             pointer_cls, tick_cls, type_ids, args):
                any_ok = True
                continue
            # 回退: 用整图推理结果中归属于本区域的刻度读数（旧逻辑保底）
            print(f"[表{gi}] 裁剪读数失败，回退到整图推理结果…")
            pts_sel = np.array(assign.get(gi, []),
                               dtype=np.float64).reshape(-1, 2)
            if len(pts_sel) < 3:
                print(f"[表{gi}] 区域内主刻度不足 3 个，跳过读数。")
                continue
            center, radius, tick_pts_kept = robust_circle_from_ticks(
                pts_sel, debug=args.debug)
            print(f"[表{gi}] 刻度圆拟合(整图): {len(pts_sel)} 个主刻度"
                  f"(有效 {len(tick_pts_kept)}) -> "
                  f"圆心=({center[0]:.1f},{center[1]:.1f}), "
                  f"半径={radius:.1f}px")
            if read_gauge(img, gi, center, radius, tick_pts_kept,
                          all_ptr_full, boxes, cls_ids, type_ids, model,
                          args, label_y):
                any_ok = True

        # 补读: 表型框之外的剩余刻度，可能还有没检出表型的表
        assigned_pts = {tuple(p) for ps in assign.values() for p in ps}
        leftover = [p for p in tick_pts_full
                    if tuple(p) not in assigned_pts]
        gi_next = len(regions)
        for _ in range(3):   # 最多补 3 张漏检的表
            if len(leftover) < 3:
                break
            pts = np.array(leftover, dtype=np.float64)
            ec, er, on_circle = split_circle_group(pts, debug=args.debug)
            if on_circle.sum() < 3:
                break
            print(f"[表{gi_next}] 检测到表型框外的刻度，按额外仪表处理…")
            if crop_and_read(model, device, img, gi_next, ec, er * 1.2,
                             pointer_cls, tick_cls, type_ids, args):
                any_ok = True
            leftover = pts[~on_circle].tolist()
            gi_next += 1
    else:
        # 未检出表型框: 按整图刻度自动划分仪表区域（支持多张表）
        print("未检出表型框，按整图刻度自动划分仪表区域")
        leftover = list(tick_pts_full)
        gi = 0
        while len(leftover) >= 3 and gi < 5:
            pts = np.array(leftover, dtype=np.float64)
            center, radius, on_circle = split_circle_group(pts,
                                                           debug=args.debug)
            if on_circle.sum() < 3:
                print("剩余刻度无法成圆，停止划分。")
                break
            print(f"[表{gi}] 刻度圆拟合(整图): {on_circle.sum()} 个主刻度 -> "
                  f"圆心=({center[0]:.1f},{center[1]:.1f}), "
                  f"半径={radius:.1f}px")
            kept = pts[on_circle]
            if read_gauge(img, gi, center, radius, kept, all_ptr_full,
                          boxes, cls_ids, type_ids, model, args, label_y):
                any_ok = True
            leftover = pts[~on_circle].tolist()
            gi += 1
        if gi == 0 and not any_ok:
            print("无法确定圆心（主刻度不足 3 个），无法读数。")

    out_path = make_out_path(args.image, args.out)
    cv2.imwrite(str(out_path), img)
    print(f"\n可视化结果已保存: {out_path.resolve()}")
    if not any_ok:
        sys.exit(1)


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------

def selftest():
    print("===== 算法自检（合成掩码）=====")

    def make_triangle(center, angle_deg, length=120, root_w=28, tip_w=4, size=400):
        mask = np.zeros((size, size), np.uint8)
        a = math.radians(angle_deg)
        d = np.array([math.cos(a), math.sin(a)])
        perp = np.array([-d[1], d[0]])
        c = np.array(center, float)
        p_root_l = c + perp * root_w / 2
        p_root_r = c - perp * root_w / 2
        p_tip = c + d * length
        cv2.fillPoly(mask, [np.array([p_root_l, p_root_r, p_tip], np.int32)], 1)
        return mask

    center = (200, 200)
    cases = [("向右 0°", 0), ("右下 45°", 45), ("向下 90°", 90),
             ("左下 135°", 135), ("向左 180°", 180), ("左上 225°", 225),
             ("向上 270°", 270), ("右上 315°", 315)]
    ok = True
    for name, true_angle in cases:
        mask = make_triangle(center, true_angle)
        r = decide_tip(mask, center=center)
        diff = abs((r["angle_deg"] - true_angle + 180) % 360 - 180)
        status = "OK" if diff < 2.0 else "FAIL"
        if diff >= 2.0:
            ok = False
        print(f"  {name}: 测得 {r['angle_deg']:.1f}° (期望 {true_angle}°) "
              f"conf={r['confidence']} [{status}]")

    # 刻度弧: 模拟差压表 6 刻度 (0@167°, 0.1@15°)
    print("\n  刻度弧: 6 刻度, 0 在 167°, 满刻度在 15°")
    arc_angles = [167, 212, 250, 294, 330, 15]
    pts = np.array([[200 + 100 * math.cos(math.radians(a)),
                     200 + 100 * math.sin(math.radians(a))] for a in arc_angles])
    z, f, span = scale_arc(pts, (200, 200))
    status = "OK" if abs(z - 167) < 0.1 and abs(f - 15) < 0.1 and abs(span - 208) < 0.1 else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"    zero={z:.1f}° full={f:.1f}° span={span:.1f}° [{status}]")

    # 读数换算 + 钳位
    print("\n  读数换算: 零点=167°, 满刻度=15°, 量程 0~0.1")
    for ang, expect in [(167, 0.0), (164.9, 0.0), (271, 0.05), (15, 0.1)]:
        rd, ratio = angle_to_reading(ang, 167, 15, 0, 0.1)
        status = "OK" if rd is not None and abs(rd - expect) < 1e-3 else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"    角度 {ang}° -> 读数 {rd} (期望 {expect}) [{status}]")

    # 网格拟合: 模拟 ex-A 7 刻度缺 600 端 + 重复检测 + 杂点(GPU 实测场景)
    print("\n  网格拟合: 7 刻度(缺 600 端) + 重复检测 + 杂点, 两种消歧")
    arc = np.array([172.0, 185.3, 202.2, 202.6, 215.8, 232.0, 245.5, 255.0])
    ties = uniform_arc_grid(arc, 7)
    # 路径1: 缺失端偏好(ex-A 配置)
    theta0, delta, missing, how = pick_arc_solution(
        ties, arc, 7, prefer="high", vmin=0.0, vmax=600.0)
    z, f = theta0 % 360.0, (theta0 + 6 * delta) % 360.0
    rd, _ = angle_to_reading(220.8, z, f, 0.0, 600.0)
    # 注: 杂点 255° 落在 600 刻度预测位置容差内, 可能被当作满刻度,
    # 两种归属性读数一致(332.9 vs 330.4), 断言读数区间而非归属。
    status = "OK" if rd is not None and 320 < rd < 345 else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"    偏好消歧: theta0={theta0:.1f}° 间隔={delta:.2f}° "
          f"missing={missing}, 角度 220.8° -> {rd:.1f} [{status}]")
    # 路径2: 数值标签消歧
    labels = [(200.0, 204.7, 1.0), (400.0, 233.8, 1.0)]
    theta0l, deltal, missingl, _ = pick_arc_solution(
        ties, arc, 7, labels=labels, vmin=0.0, vmax=600.0)
    zl, fl = theta0l % 360.0, (theta0l + 6 * deltal) % 360.0
    rdl, _ = angle_to_reading(220.8, zl, fl, 0.0, 600.0)
    status = "OK" if rdl is not None and 320 < rdl < 345 else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"    标签消歧: theta0={theta0l:.1f}° missing={missingl}, "
          f"读数={rdl:.1f} [{status}]")

    print("\n自检" + ("全部通过。" if ok else "存在失败项，请检查算法。"))
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="指针仪表读数（按表型自动配置）")
    p.add_argument("--model", default=RUN_MODEL, help="模型路径")
    p.add_argument("--image", default=RUN_IMAGE or None, help="测试图片路径")
    p.add_argument("--dir", default=RUN_DIR or None,
                   help="批量处理：图片文件夹路径（遍历其中所有图片）")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    p.add_argument("--helmet-conf", type=float, default=0.15,
                   help="劳保类(helmet/vest/gloves)独立阈值，低于 --conf 以"
                        "减少安全帽漏报")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="推理输入分辨率（大图建议 1280 或以上）")
    p.add_argument("--min", type=float, help="量程最小值（覆盖自动配置）")
    p.add_argument("--max", type=float, help="量程最大值（覆盖自动配置）")
    p.add_argument("--zero-deg", type=float,
                   help="零刻度角度（覆盖刻度弧自动计算，需与 --full-deg 同用）")
    p.add_argument("--full-deg", type=float,
                   help="满刻度角度（覆盖刻度弧自动计算，需与 --zero-deg 同用）")
    p.add_argument("--pointer-class", type=int, help="指针类别 id（覆盖自动匹配）")
    p.add_argument("--tip", default=None,
                   choices=["auto", "thin", "wide", "far", "near"],
                   help="针尖判据（覆盖表型配置）: auto=投票; thin=窄端; "
                        "wide=宽端; far=离圆心远端; near=近端")
    p.add_argument("--out", help="可视化输出路径")
    p.add_argument("--refine", action="store_true",
                   help="开启颜色精修（默认关闭，粗分割掩码方向更可靠）")
    p.add_argument("--debug", action="store_true", help="打印调试细节")
    p.add_argument("--selftest", action="store_true", help="仅运行算法自检")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.selftest:
        selftest()
    if args.dir:
        dir_path = Path(args.dir)
        if not dir_path.is_dir():
            print(f"文件夹不存在: {args.dir}")
            sys.exit(2)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(p for p in dir_path.iterdir()
                       if p.suffix.lower() in exts
                       and not p.stem.endswith("_result"))
        if not files:
            print(f"文件夹中没有图片: {args.dir}")
            sys.exit(2)
        if args.out:
            print("提示: 批量模式下忽略 --out，结果图自动存到 result 子文件夹。")
            args.out = None
        print(f"批量模式: {args.dir} 下共 {len(files)} 张图片")
        ok = fail = 0
        for i, fp in enumerate(files, 1):
            print(f"\n########## [{i}/{len(files)}] {fp.name} ##########")
            args.image = str(fp)
            try:
                run_inference(args)
                ok += 1
            except SystemExit as e:
                if e.code == 0:
                    ok += 1          # 正常跳过（如无仪表的图）
                else:
                    fail += 1        # 真正的失败
            except Exception as e:
                fail += 1
                print(f"处理失败: {e}")
        print(f"\n===== 批量完成: 成功 {ok}, 失败 {fail}, 共 {len(files)} =====")
        sys.exit(0 if fail == 0 else 1)
    if not args.image:
        print("请提供 --image 测试图片，或使用 --dir 批量处理文件夹，"
              "或使用 --selftest 运行算法自检。")
        sys.exit(2)
    run_inference(args)
