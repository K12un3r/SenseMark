"""
SQLite 数据库模块：管理项目、图像、切片任务、标注结果。
"""

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional


_default_db = "sensemark.db"


def _db(db_path: Optional[str] = None) -> str:
    return db_path if db_path is not None else _default_db


def _dict_factory(cursor: sqlite3.Cursor, row: tuple) -> dict:
    cols = [col[0] for col in cursor.description]
    return dict(zip(cols, row))


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(_db(db_path))
    conn.row_factory = _dict_factory
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def _tx(db_path: Optional[str] = None):
    conn = get_connection(_db(db_path))
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with _tx(db_path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS project (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT DEFAULT '',
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS image (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                bands INTEGER DEFAULT 3,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tile_task (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
                window_size INTEGER DEFAULT 512,
                overlap INTEGER DEFAULT 64,
                status TEXT DEFAULT 'pending',
                tile_count INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tile (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL REFERENCES tile_task(id) ON DELETE CASCADE,
                row INTEGER NOT NULL,
                col INTEGER NOT NULL,
                path TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS annotation_task (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
                model TEXT DEFAULT 'yolov8n.pt',
                status TEXT DEFAULT 'pending',
                detection_count INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS detection (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                annotation_task_id INTEGER NOT NULL REFERENCES annotation_task(id) ON DELETE CASCADE,
                tile_id INTEGER,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                created_at REAL NOT NULL
            );
        """)


# ─── Project CRUD ───────────────────────────────────────────

def create_project(name: str, description: str = "", db_path: Optional[str] = None) -> dict:
    with _tx(db_path) as db:
        now = time.time()
        cur = db.execute(
            "INSERT INTO project (name, description, created_at) VALUES (?, ?, ?)",
            (name, description, now),
        )
        return {"id": cur.lastrowid, "name": name, "description": description, "created_at": now}


def list_projects(db_path: Optional[str] = None) -> List[dict]:
    conn = get_connection(db_path)
    rows = conn.execute("SELECT * FROM project ORDER BY created_at DESC").fetchall()
    conn.close()
    return rows


# ─── Image CRUD ──────────────────────────────────────────────

def add_image(project_id: int, filename: str, path: str, width: int = 0, height: int = 0,
              bands: int = 3, db_path: Optional[str] = None) -> dict:
    with _tx(db_path) as db:
        now = time.time()
        cur = db.execute(
            "INSERT INTO image (project_id, filename, path, width, height, bands, created_at) VALUES (?,?,?,?,?,?,?)",
            (project_id, filename, path, width, height, bands, now),
        )
        return {"id": cur.lastrowid, "project_id": project_id, "filename": filename, "path": path}


def list_images(project_id: int = None, db_path: Optional[str] = None) -> List[dict]:
    conn = get_connection(db_path)
    if project_id:
        rows = conn.execute("SELECT * FROM image WHERE project_id=? ORDER BY created_at DESC", (project_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM image ORDER BY created_at DESC").fetchall()
    conn.close()
    return rows


# ─── Tile Task CRUD ──────────────────────────────────────────

def create_tile_task(image_id: int, window_size: int = 512, overlap: int = 64,
                     db_path: Optional[str] = None) -> dict:
    with _tx(db_path) as db:
        now = time.time()
        cur = db.execute(
            "INSERT INTO tile_task (image_id, window_size, overlap, created_at) VALUES (?,?,?,?)",
            (image_id, window_size, overlap, now),
        )
        return {"id": cur.lastrowid, "image_id": image_id, "window_size": window_size, "overlap": overlap}


def complete_tile_task(task_id: int, tile_count: int, db_path: Optional[str] = None) -> None:
    with _tx(db_path) as db:
        db.execute("UPDATE tile_task SET status='completed', tile_count=? WHERE id=?", (tile_count, task_id))


def add_tiles(task_id: int, tile_data: List[Dict[str, Any]], db_path: Optional[str] = None) -> List[int]:
    with _tx(db_path) as db:
        now = time.time()
        ids = []
        for t in tile_data:
            cur = db.execute(
                "INSERT INTO tile (task_id, row, col, path, created_at) VALUES (?,?,?,?,?)",
                (task_id, t["row"], t["col"], t["path"], now),
            )
            ids.append(cur.lastrowid)
        return ids


# ─── Annotation Task CRUD ────────────────────────────────────

def create_annotation_task(image_id: int, model: str = "yolov8n.pt",
                           db_path: Optional[str] = None) -> dict:
    with _tx(db_path) as db:
        now = time.time()
        cur = db.execute(
            "INSERT INTO annotation_task (image_id, model, created_at) VALUES (?,?,?)",
            (image_id, model, now),
        )
        return {"id": cur.lastrowid, "image_id": image_id, "model": model}


def complete_annotation_task(task_id: int, detection_count: int, db_path: Optional[str] = None) -> None:
    with _tx(db_path) as db:
        db.execute(
            "UPDATE annotation_task SET status='completed', detection_count=? WHERE id=?",
            (detection_count, task_id),
        )


def add_detections(task_id: int, dets: List[Dict[str, Any]], db_path: Optional[str] = None) -> List[int]:
    with _tx(db_path) as db:
        now = time.time()
        ids = []
        for d in dets:
            cur = db.execute(
                "INSERT INTO detection (annotation_task_id, tile_id, class_name, confidence, x1, y1, x2, y2, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (task_id, d.get("tile_id"), d["class_name"], d["confidence"],
                 d["x1"], d["y1"], d["x2"], d["y2"], now),
            )
            ids.append(cur.lastrowid)
        return ids


def get_project_summary(project_id: int, db_path: Optional[str] = None) -> dict:
    conn = get_connection(db_path)
    proj = conn.execute("SELECT * FROM project WHERE id=?", (project_id,)).fetchone()
    if not proj:
        conn.close()
        return {}
    images = conn.execute("SELECT * FROM image WHERE project_id=?", (project_id,)).fetchall()
    conn.close()
    return {"project": proj, "image_count": len(images), "images": images}
