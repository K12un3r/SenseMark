"""
SenseMark 统一 CLI 入口。
"""

import argparse
import json
import os
import sys

from .slicer import slice_tif
from .annotator import run_detection
from .converter import to_voc, to_coco


def cmd_slice(args):
    results = slice_tif(
        src_path=args.src,
        out_dir=args.out_dir,
        window_size=args.window_size,
        overlap=args.overlap,
        num_workers=args.workers,
        skip_empty=not args.keep_empty,
    )
    print(f"完成：{len(results)} 个瓦片 -> {os.path.abspath(args.out_dir)}")


def cmd_annotate(args):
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
    total = sum(len(d["boxes"]) for d in detections)
    print(f"完成：{len(detections)} 张图像，{total} 个目标 -> {args.output}")


def cmd_convert(args):
    with open(args.detections, "r", encoding="utf-8") as f:
        detections = json.load(f)
    base = os.path.splitext(args.detections)[0]
    voc_dir = f"{base}_voc"
    coco_path = f"{base}_coco.json"
    voc_files = to_voc(detections, voc_dir)
    to_coco(detections, coco_path)
    print(f"VOC:  {len(voc_files)} XML -> {voc_dir}")
    print(f"COCO:                     -> {coco_path}")


def cmd_pipeline(args):
    """一键执行：切片 -> AI 预标注 -> VOC/COCO 转换。"""
    print("=" * 50)
    print("SenseMark 全自动标注流水线")
    print("=" * 50)

    print("\n[1/3] 切片...")
    tiles = slice_tif(
        src_path=args.src,
        out_dir=args.out_dir,
        window_size=args.window_size,
        overlap=args.overlap,
        num_workers=args.workers,
        skip_empty=True,
    )
    print(f"  -> {len(tiles)} 个瓦片")

    if not tiles:
        print("无有效瓦片，流水线终止。")
        return

    print("\n[2/3] AI 预标注...")
    detections = run_detection(
        image_dir=args.out_dir,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save_txt=True,
    )
    det_file = os.path.join(args.out_dir, "pipeline_detections.json")
    with open(det_file, "w", encoding="utf-8") as f:
        json.dump(detections, f, ensure_ascii=False, indent=2)
    total = sum(len(d["boxes"]) for d in detections)
    print(f"  -> {len(detections)} 张图像，{total} 个目标")

    print("\n[3/3] 格式转换...")
    base = os.path.splitext(det_file)[0]
    voc_files = to_voc(detections, f"{base}_voc")
    to_coco(detections, f"{base}_coco.json")
    print(f"  -> VOC: {len(voc_files)} 文件, COCO: 1 文件")

    print("\n✅ SenseMark 流水线完成")


def main():
    parser = argparse.ArgumentParser(description="SenseMark 遥感影像切片与标注系统")
    sub = parser.add_subparsers(dest="command", help="子命令")

    # slice
    p_slice = sub.add_parser("slice", help="TIF 切片")
    p_slice.add_argument("src", help="输入 TIF")
    p_slice.add_argument("-o", "--out-dir", default="tiles")
    p_slice.add_argument("-s", "--window-size", type=int, default=512)
    p_slice.add_argument("--overlap", type=int, default=64)
    p_slice.add_argument("-w", "--workers", type=int, default=0)
    p_slice.add_argument("--keep-empty", action="store_true")

    # annotate
    p_ann = sub.add_parser("annotate", help="AI 预标注")
    p_ann.add_argument("image_dir")
    p_ann.add_argument("-m", "--model", default="yolov8n.pt")
    p_ann.add_argument("--conf", type=float, default=0.25)
    p_ann.add_argument("--iou", type=float, default=0.45)
    p_ann.add_argument("--device", default="cpu")
    p_ann.add_argument("-o", "--output", default="detections.json")
    p_ann.add_argument("--save-img", action="store_true")

    # convert
    p_conv = sub.add_parser("convert", help="标注格式转换")
    p_conv.add_argument("detections", help="detections.json")

    # pipeline
    p_pipe = sub.add_parser("pipeline", help="一键流水线")
    p_pipe.add_argument("src", help="输入 TIF")
    p_pipe.add_argument("-o", "--out-dir", default="tiles")
    p_pipe.add_argument("-s", "--window-size", type=int, default=512)
    p_pipe.add_argument("--overlap", type=int, default=64)
    p_pipe.add_argument("-w", "--workers", type=int, default=0)
    p_pipe.add_argument("-m", "--model", default="yolov8n.pt")
    p_pipe.add_argument("--conf", type=float, default=0.25)
    p_pipe.add_argument("--iou", type=float, default=0.45)
    p_pipe.add_argument("--device", default="cpu")

    # serve
    sub.add_parser("serve", help="启动 FastAPI 服务")

    args = parser.parse_args()

    if args.command == "slice":
        cmd_slice(args)
    elif args.command == "annotate":
        cmd_annotate(args)
    elif args.command == "convert":
        cmd_convert(args)
    elif args.command == "pipeline":
        cmd_pipeline(args)
    elif args.command == "serve":
        from .api import main as serve_main
        serve_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
