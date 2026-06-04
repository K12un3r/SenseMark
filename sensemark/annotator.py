"""
AI 预标注模块：基于 YOLOv8 对瓦片进行目标检测推理，生成标注结果。
"""

import argparse
import json
import os
from typing import Dict, List, Optional

from ultralytics import YOLO


def run_detection(
    image_dir: str,
    model_path: str = "yolov8n.pt",
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "cpu",
    save: bool = False,
    save_txt: bool = False,
    progress_callback=None,
) -> List[Dict]:
    """
    对目录下所有图像运行 YOLOv8 推理。

    Args:
        image_dir: 输入图像目录。
        model_path: YOLO 模型权重路径或名称。
        conf: 置信度阈值。
        iou: NMS IoU 阈值。
        device: 推理设备 ("cpu", "cuda", "0", "mps")。
        save: 是否保存标注后图像。
        save_txt: 是否保存 YOLO 格式 txt。
        progress_callback: 可选的进度回调，签名为 f(current, total)。

    Returns:
        每张图像的检测结果列表，每条记录含 image, boxes, scores, classes。
    """
    model = YOLO(model_path)

    if progress_callback:
        import glob as _glob
        exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
        img_paths = []
        for ext in exts:
            img_paths.extend(_glob.glob(os.path.join(image_dir, ext)))
            img_paths.extend(_glob.glob(os.path.join(image_dir, ext.upper())))
        img_paths = sorted(set(img_paths))
        total = len(img_paths)
        progress_callback(0, total)  # 开始

    results = model.predict(
        source=image_dir,
        conf=conf,
        iou=iou,
        device=device,
        save=save,
        save_txt=save_txt,
        verbose=False,
    )

    detections: List[Dict] = []
    for r in results:
        detections.append(_parse_result(r, model))

    if progress_callback:
        progress_callback(len(detections), total)

    return detections


def _parse_result(r, model) -> Dict:
    boxes = r.boxes
    if boxes is not None and len(boxes) > 0:
        return {
            "image": os.path.basename(r.path),
            "path": r.path,
            "boxes": boxes.xyxy.cpu().tolist(),
            "scores": boxes.conf.cpu().tolist(),
            "classes": boxes.cls.cpu().int().tolist(),
            "class_names": [model.names[int(c)] for c in boxes.cls.cpu().int().tolist()],
            "image_size": list(r.orig_shape),
        }
    return {
        "image": os.path.basename(r.path),
        "path": r.path,
        "boxes": [],
        "scores": [],
        "classes": [],
        "class_names": [],
        "image_size": list(r.orig_shape),
    }


def main():
    parser = argparse.ArgumentParser(description="SenseMark AI 预标注工具")
    parser.add_argument("image_dir", help="输入图像目录")
    parser.add_argument("-m", "--model", default="yolov8n.pt", help="YOLO 模型路径 (默认: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--device", default="cpu", help="推理设备")
    parser.add_argument("-o", "--output", default="detections.json", help="检测结果 JSON 输出路径")
    parser.add_argument("--save-img", action="store_true", help="保存标注后图像")
    args = parser.parse_args()

    detections = run_detection(
        image_dir=args.image_dir,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save_img,
        save_txt=True,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(detections, f, ensure_ascii=False, indent=2)
    total_boxes = sum(len(d["boxes"]) for d in detections)
    print(f"完成：{len(detections)} 张图像，共检测 {total_boxes} 个目标 -> {args.output}")


if __name__ == "__main__":
    main()
