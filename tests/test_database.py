"""测试 SQLite 数据库模块。"""

import os
import tempfile

import pytest

from sensemark.database import (
    init_db,
    create_project,
    list_projects,
    add_image,
    list_images,
    create_tile_task,
    complete_tile_task,
    add_tiles,
    create_annotation_task,
    complete_annotation_task,
    add_detections,
    get_project_summary,
)


@pytest.fixture
def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    os.unlink(path)


class TestProjectCrud:
    def test_create_and_list(self, db_path):
        p = create_project("测试项目", "遥感测试", db_path)
        assert p["name"] == "测试项目"
        projects = list_projects(db_path)
        assert len(projects) == 1

    def test_unique_name(self, db_path):
        create_project("proj", db_path=db_path)
        with pytest.raises(Exception):
            create_project("proj", db_path=db_path)


class TestImageCrud:
    def test_add_and_list(self, db_path):
        p = create_project("p", db_path=db_path)
        img = add_image(p["id"], "a.tif", "/tmp/a.tif", 1024, 1024, 3, db_path)
        assert img["filename"] == "a.tif"
        imgs = list_images(p["id"], db_path)
        assert len(imgs) == 1


class TestTileTask:
    def test_lifecycle(self, db_path):
        p = create_project("p", db_path=db_path)
        img = add_image(p["id"], "a.tif", "/tmp/a.tif", db_path=db_path)
        task = create_tile_task(img["id"], 512, 64, db_path)
        tile_ids = add_tiles(task["id"], [{"row": 0, "col": 0, "path": "/tmp/t.tif"}], db_path)
        assert len(tile_ids) == 1
        complete_tile_task(task["id"], 1, db_path)


class TestAnnotationTask:
    def test_lifecycle(self, db_path):
        p = create_project("p", db_path=db_path)
        img = add_image(p["id"], "a.tif", "/tmp/a.tif", db_path=db_path)
        task = create_annotation_task(img["id"], "yolov8n.pt", db_path)
        det_ids = add_detections(task["id"], [
            {"class_name": "car", "confidence": 0.9, "x1": 10, "y1": 20, "x2": 100, "y2": 200}
        ], db_path)
        assert len(det_ids) == 1
        complete_annotation_task(task["id"], 1, db_path)


class TestSummary:
    def test_summary(self, db_path):
        p = create_project("p", db_path=db_path)
        add_image(p["id"], "a.tif", "/tmp/a.tif", db_path=db_path)
        add_image(p["id"], "b.tif", "/tmp/b.tif", db_path=db_path)
        summary = get_project_summary(p["id"], db_path)
        assert summary["image_count"] == 2
        assert len(summary["images"]) == 2
