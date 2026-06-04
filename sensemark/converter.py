"""
标注格式转换模块：YOLO 检测结果 -> VOC XML / COCO JSON。
"""

import json
import os
import xml.etree.ElementTree as ET
from typing import Dict, List


def to_voc(
    detections: List[Dict],
    out_dir: str,
    class_names: List[str] = None,
) -> List[str]:
    """
    将 YOLO 检测结果转换为 PASCAL VOC XML 格式。

    Args:
        detections: run_detection() 返回的检测结果列表。
        out_dir: 输出 XML 目录。
        class_names: 类别名称列表（可覆盖模型默认类别）。

    Returns:
        生成的 XML 文件路径列表。
    """
    os.makedirs(out_dir, exist_ok=True)
    xml_paths: List[str] = []

    for det in detections:
        fname = os.path.splitext(det["image"])[0]
        root = ET.Element("annotation")

        ET.SubElement(root, "folder").text = os.path.basename(out_dir)
        ET.SubElement(root, "filename").text = det["image"]

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(det["image_size"][1])
        ET.SubElement(size, "height").text = str(det["image_size"][0])
        ET.SubElement(size, "depth").text = "3"

        for box, cls_id, score, name in zip(det["boxes"], det["classes"], det["scores"], det.get("class_names", [])):
            x1, y1, x2, y2 = box
            if class_names and cls_id < len(class_names):
                name = class_names[cls_id]

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = name
            ET.SubElement(obj, "difficult").text = "0"
            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(int(x1))
            ET.SubElement(bndbox, "ymin").text = str(int(y1))
            ET.SubElement(bndbox, "xmax").text = str(int(x2))
            ET.SubElement(bndbox, "ymax").text = str(int(y2))

        xml_path = os.path.join(out_dir, f"{fname}.xml")
        tree = ET.ElementTree(root)
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
        xml_paths.append(xml_path)

    return xml_paths


def to_coco(
    detections: List[Dict],
    out_path: str,
    class_names: List[str] = None,
) -> str:
    """
    将 YOLO 检测结果转换为 COCO JSON 格式。

    Args:
        detections: run_detection() 返回的检测结果列表。
        out_path: 输出 JSON 路径。
        class_names: 类别名称列表。

    Returns:
        输出文件路径。
    """
    # 收集所有类别名称
    all_names: List[str] = list(class_names) if class_names else []
    if not all_names:
        seen = set()
        for det in detections:
            for name in det.get("class_names", []):
                if name not in seen:
                    all_names.append(name)
                    seen.add(name)

    categories = [
        {"id": i + 1, "name": name, "supercategory": "none"}
        for i, name in enumerate(all_names)
    ]
    name_to_id = {c["name"]: c["id"] for c in categories}

    images = []
    annotations = []
    ann_id = 1

    for img_id, det in enumerate(detections, 1):
        images.append({
            "id": img_id,
            "file_name": det["image"],
            "width": det["image_size"][1],
            "height": det["image_size"][0],
        })

        if class_names:
            # 使用外部提供的类别名（按 class ID 索引）
            for box, cls_id, score in zip(det["boxes"], det["classes"], det["scores"]):
                x1, y1, x2, y2 = box
                name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                cat_id = name_to_id.get(name, 1)
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0, "score": round(score, 4),
                })
                ann_id += 1
        else:
            # 使用模型自带的类别名（与 boxes 数组平行对齐）
            for box, name, score in zip(det["boxes"], det["class_names"], det["scores"]):
                x1, y1, x2, y2 = box
                cat_id = name_to_id.get(name, 1)
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0, "score": round(score, 4),
                })
                ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)
    return out_path


def convert(detections_path: str) -> None:
    """CLI 入口：读取检测 JSON 并同时生成 VOC 和 COCO 标注。"""
    with open(detections_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    base = os.path.splitext(detections_path)[0]
    voc_dir = f"{base}_voc"
    coco_path = f"{base}_coco.json"

    voc_files = to_voc(detections, voc_dir)
    coco_file = to_coco(detections, coco_path)
    print(f"VOC:  {len(voc_files)} 个文件 -> {voc_dir}")
    print(f"COCO: {len(detections)} 张图像 -> {coco_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SenseMark 标注格式转换工具")
    parser.add_argument("detections", help="detections.json 路径")
    args = parser.parse_args()
    convert(args.detections)
