# -*- coding: utf-8 -*-
"""
纯 YOLO 单图检测脚本（不读数，只看检测效果）
============================================
对单张图片跑一次推理，把检测框/分割掩码/类别/置信度画到图上并保存。

用法：
    直接点 Run（改下面 RUN_MODEL / RUN_IMAGE 配置）
    python detect_only.py --model best.pt --image test.jpg
    python detect_only.py --model best.pt --image test.jpg --conf 0.3 --imgsz 1280
"""

import argparse
from pathlib import Path

import cv2

# ---------------------------------------------------------------------------
# ★ 点 Run 直接运行的配置（命令行传参优先）
# ---------------------------------------------------------------------------
RUN_MODEL = "best.pt"                # 模型路径
RUN_IMAGE = r"D:\YLN\hat_yibiao\yibiao_hat_testimg\yibiao2.jpg"   # 单张图片路径


def parse_args():
    p = argparse.ArgumentParser(description="纯 YOLO 单图检测（不读数）")
    p.add_argument("--model", default=RUN_MODEL, help="模型路径")
    p.add_argument("--image", default=RUN_IMAGE or None, help="图片路径")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    p.add_argument("--imgsz", type=int, default=1280, help="推理分辨率")
    p.add_argument("--out", default=None, help="输出路径（默认: 图片名_detect.jpg）")
    p.add_argument("--no-mask", action="store_true", help="只画框，不画分割掩码")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.image:
        print("请在 RUN_IMAGE 填图片路径，或用 --image 指定。")
        raise SystemExit(2)

    from ultralytics import YOLO
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    print(f"模型类别: {model.names}")
    print(f"推理设备: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    results = model.predict(source=args.image, conf=args.conf,
                            imgsz=args.imgsz, verbose=False, device=device)
    res = results[0]

    boxes = res.boxes
    n = 0 if boxes is None else len(boxes)
    print(f"\n===== 检测结果: 共 {n} 个目标 =====")
    if n:
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        summary = {}
        for i, cid in enumerate(cls_ids):
            name = str(model.names[cid])
            summary[name] = summary.get(name, 0) + 1
            x1, y1, x2, y2 = xyxy[i]
            print(f"  {name}: conf={confs[i]:.3f}, "
                  f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
        print(f"汇总: {summary}")

    # 画结果: res.plot() 自带框+掩码+标签; --no-mask 时只画框
    if args.no_mask or res.masks is None:
        img = res.orig_img.copy()
        if n:
            for i, cid in enumerate(cls_ids):
                name = str(model.names[cid])
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 140, 255), 2)
                text = f"{name} {confs[i]:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                              0.6, 2)
                ty = max(y1 - 6, th + 8)
                cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4),
                              (0, 140, 255), -1)
                cv2.putText(img, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)
    else:
        img = res.plot()   # 分割掩码 + 框 + 标签

    if args.out:
        out_path = Path(args.out)
    else:
        res_dir = Path(args.image).parent / "detect"
        res_dir.mkdir(exist_ok=True)
        out_path = res_dir / (Path(args.image).stem + "_detect.jpg")
    cv2.imwrite(str(out_path), img)
    print(f"\n结果图已保存: {out_path.resolve()}")


if __name__ == "__main__":
    main()
