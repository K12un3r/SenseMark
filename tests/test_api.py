"""测试 FastAPI 接口。"""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

from sensemark.api import app


@pytest.fixture
def client():
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    import sensemark.database as db_mod
    db_mod._default_db = tmp_db
    db_mod.init_db(tmp_db)
    with TestClient(app) as c:
        yield c
    os.unlink(tmp_db)


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestProjectAPI:
    def test_create_and_list(self, client):
        resp = client.post("/projects", json={"name": "api-test", "description": "测试"})
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "api-test"

        resp2 = client.get("/projects")
        assert resp2.status_code == 200
        assert len(resp2.json()) == 1

    def test_get_project(self, client):
        resp = client.post("/projects", json={"name": "p1"})
        pid = resp.json()["id"]
        resp2 = client.get(f"/projects/{pid}")
        assert resp2.status_code == 200
        assert resp2.json()["project"]["name"] == "p1"


class TestImageAPI:
    def test_add_and_list(self, client):
        proj = client.post("/projects", json={"name": "img-test"}).json()
        resp = client.post("/images", json={
            "project_id": proj["id"],
            "filename": "test.tif",
            "path": "/tmp/test.tif",
        })
        assert resp.status_code == 201
        imgs = client.get("/images", params={"project_id": proj["id"]})
        assert imgs.status_code == 200
        assert len(imgs.json()) == 1


class TestTileTaskAPI:
    def test_create_and_complete(self, client):
        proj = client.post("/projects", json={"name": "tt"}).json()
        img = client.post("/images", json={
            "project_id": proj["id"], "filename": "t.tif", "path": "/tmp/t.tif"
        }).json()
        task = client.post("/tile-tasks", json={"image_id": img["id"]}).json()
        assert task["image_id"] == img["id"]

        client.put(f"/tile-tasks/{task['id']}/complete", params={"tile_count": 4})
        # 无异常即通过


class TestAnnotationTaskAPI:
    def test_create_and_add_detections(self, client):
        proj = client.post("/projects", json={"name": "at"}).json()
        img = client.post("/images", json={
            "project_id": proj["id"], "filename": "t.tif", "path": "/tmp/t.tif"
        }).json()
        task = client.post("/annotation-tasks", json={"image_id": img["id"]}).json()

        resp = client.post(f"/annotation-tasks/{task['id']}/detections", json=[{
            "class_name": "car", "confidence": 0.9,
            "x1": 10, "y1": 20, "x2": 100, "y2": 200,
        }])
        assert resp.status_code == 201
        assert resp.json()["added"] == 1
