"""测试标注格式转换模块。"""

import json
import os
import tempfile
import xml.etree.ElementTree as ET

from sensemark.converter import to_voc, to_coco


SAMPLE_DETECTIONS = [
    {
        "image": "test_tile.tif",
        "path": "/tmp/test_tile.tif",
        "boxes": [[10.0, 20.0, 100.0, 200.0], [300.0, 400.0, 500.0, 550.0]],
        "scores": [0.95, 0.82],
        "classes": [0, 1],
        "class_names": ["car", "tree"],
        "image_size": [512, 512],
    },
    {
        "image": "test_tile2.tif",
        "path": "/tmp/test_tile2.tif",
        "boxes": [],
        "scores": [],
        "classes": [],
        "class_names": [],
        "image_size": [512, 512],
    },
]


class TestToVOC:
    def test_generates_xml_files(self):
        out_dir = tempfile.mkdtemp()
        paths = to_voc(SAMPLE_DETECTIONS, out_dir)
        assert len(paths) == 2
        assert all(p.endswith(".xml") for p in paths)
        assert all(os.path.isfile(p) for p in paths)

    def test_xml_structure(self):
        out_dir = tempfile.mkdtemp()
        paths = to_voc(SAMPLE_DETECTIONS, out_dir)
        tree = ET.parse(paths[0])
        root = tree.getroot()
        assert root.tag == "annotation"
        objects = root.findall("object")
        assert len(objects) == 2
        assert objects[0].find("name").text == "car"


class TestToCOCO:
    def test_generates_coco_json(self):
        out_path = os.path.join(tempfile.mkdtemp(), "coco.json")
        result = to_coco(SAMPLE_DETECTIONS, out_path)
        assert os.path.isfile(result)
        with open(result) as f:
            data = json.load(f)
        assert "images" in data
        assert "annotations" in data
        assert "categories" in data
        assert len(data["images"]) == 2
        assert len(data["annotations"]) == 2
        assert len(data["categories"]) == 2

    def test_image_empty(self):
        out_path = os.path.join(tempfile.mkdtemp(), "coco.json")
        to_coco(SAMPLE_DETECTIONS, out_path)
        with open(out_path) as f:
            data = json.load(f)
        imgs = data["images"]
        assert imgs[1]["file_name"] == "test_tile2.tif"
