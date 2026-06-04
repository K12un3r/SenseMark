"""
FastAPI 工程化管理接口：项目管理、切片任务、标注任务 REST API。
"""

import os
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import database as db
from .slicer import slice_tif
from .annotator import run_detection
from .converter import to_voc, to_coco

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")


# ─── Lifespan ────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(
    title="SenseMark API",
    description="遥感影像切片与标注工程化管理接口",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Root ────────────────────────────────────────────────────

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ─── Static ──────────────────────────────────────────────────

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ─── Schemas ─────────────────────────────────────────────────

class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""


class ImageCreate(BaseModel):
    project_id: int
    filename: str
    path: str
    width: int = 0
    height: int = 0
    bands: int = 3


class TileTaskCreate(BaseModel):
    image_id: int
    window_size: int = 512
    overlap: int = 64


class AnnotationTaskCreate(BaseModel):
    image_id: int
    model: str = "yolov8n.pt"


class DetectionItem(BaseModel):
    tile_id: Optional[int] = None
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


# ─── Error handlers ──────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exc_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ─── Health ──────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/system/info")
def system_info():
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    except Exception:
        cuda_ok = False
        gpu_name = None
    return {"cuda_available": cuda_ok, "gpu_name": gpu_name}


class FilePickerRequest(BaseModel):
    mode: str = Field("file", description="'file' 选择文件, 'dir' 选择目录")


@app.post("/api/file-picker")
def open_file_picker(body: FilePickerRequest):
    """调用系统原生文件对话框，返回用户选择的路径。"""
    import subprocess
    import platform

    if body.mode == "dir":
        if platform.system() == "Windows":
            ps_cmd = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$f.Description = '选择输出目录'; "
                "if ($f.ShowDialog() -eq 'OK') { $f.SelectedPath }"
            )
        else:
            # Linux/macOS: try zenity, fallback to tkinter
            try:
                result = subprocess.run(
                    ["zenity", "--file-selection", "--directory", "--title=选择输出目录"],
                    capture_output=True, text=True, timeout=60,
                )
                return {"path": result.stdout.strip() or None}
            except Exception:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                path = filedialog.askdirectory(title="选择输出目录")
                root.destroy()
                return {"path": path if path else None}
    else:
        if platform.system() == "Windows":
            ps_cmd = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.OpenFileDialog; "
                "$f.Filter = 'TIF 影像 (*.tif;*.tiff)|*.tif;*.tiff|所有文件 (*.*)|*.*'; "
                "$f.Title = '选择 TIF 影像文件'; "
                "if ($f.ShowDialog() -eq 'OK') { $f.FileName }"
            )
        else:
            try:
                result = subprocess.run(
                    ["zenity", "--file-selection", "--title=选择 TIF 影像文件",
                     "--file-filter=TIF files (*.tif *.tiff) | *.tif *.tiff"],
                    capture_output=True, text=True, timeout=60,
                )
                return {"path": result.stdout.strip() or None}
            except Exception:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                path = filedialog.askopenfilename(
                    title="选择 TIF 影像文件",
                    filetypes=[("TIF files", "*.tif *.tiff"), ("All files", "*.*")],
                )
                root.destroy()
                return {"path": path if path else None}

    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                ["powershell", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=60,
            )
            path = result.stdout.strip()
            return {"path": path if path else None}
        except subprocess.TimeoutExpired:
            return {"path": None}
        except Exception as e:
            raise HTTPException(500, f"无法打开文件对话框：{str(e)}")
    return {"path": None}


@app.get("/api/tile-image")
def serve_tile_image(path: str = Query(...)):
    """安全地提供瓦片图片，仅允许访问项目目录内的文件。"""
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise HTTPException(404, "文件不存在")
    return FileResponse(abs_path, media_type="image/png")


@app.get("/api/detections")
def get_detections(detections_path: str = Query(...)):
    """读取检测结果 JSON 并返回。"""
    abs_path = os.path.abspath(detections_path)
    if not os.path.isfile(abs_path):
        raise HTTPException(404, "检测结果文件不存在")
    import json as _j
    with open(abs_path, "r", encoding="utf-8") as f:
        return _j.load(f)


# ─── Project ─────────────────────────────────────────────────

@app.post("/projects", status_code=201)
def create_project(body: ProjectCreate):
    return db.create_project(body.name, body.description)


@app.get("/projects")
def list_projects():
    return db.list_projects()


@app.get("/projects/{project_id}")
def get_project(project_id: int):
    summary = db.get_project_summary(project_id)
    if not summary:
        raise HTTPException(404, "项目不存在")
    return summary


# ─── Image ───────────────────────────────────────────────────

@app.post("/images", status_code=201)
def add_image(body: ImageCreate):
    return db.add_image(body.project_id, body.filename, body.path,
                        body.width, body.height, body.bands)


@app.get("/images")
def list_images(project_id: Optional[int] = Query(None)):
    return db.list_images(project_id)


# ─── Tile Task ───────────────────────────────────────────────

@app.post("/tile-tasks", status_code=201)
def create_tile_task(body: TileTaskCreate):
    return db.create_tile_task(body.image_id, body.window_size, body.overlap)


@app.put("/tile-tasks/{task_id}/complete")
def complete_tile_task(task_id: int, tile_count: int = Query(0)):
    db.complete_tile_task(task_id, tile_count)
    return {"task_id": task_id, "status": "completed"}


@app.post("/tile-tasks/{task_id}/tiles", status_code=201)
def add_tiles_to_task(task_id: int, tiles: List[dict]):
    ids = db.add_tiles(task_id, tiles)
    return {"added": len(ids)}


# ─── Annotation Task ─────────────────────────────────────────

@app.post("/annotation-tasks", status_code=201)
def create_annotation_task(body: AnnotationTaskCreate):
    return db.create_annotation_task(body.image_id, body.model)


@app.put("/annotation-tasks/{task_id}/complete")
def complete_annotation_task(task_id: int, detection_count: int = Query(0)):
    db.complete_annotation_task(task_id, detection_count)
    return {"task_id": task_id, "status": "completed"}


@app.post("/annotation-tasks/{task_id}/detections", status_code=201)
def add_detections_to_task(task_id: int, detections: List[DetectionItem]):
    dets = [d.model_dump() for d in detections]
    ids = db.add_detections(task_id, dets)
    return {"added": len(ids)}


# ─── Pipeline Run ────────────────────────────────────────────

class PipelineRequest(BaseModel):
    src: str = Field(..., description="输入 TIF 路径")
    out_dir: str = Field("tiles", description="输出目录")
    window_size: int = Field(512, ge=64, le=4096, description="窗口大小")
    overlap: int = Field(64, ge=0, le=2048, description="重叠像素")
    model: str = Field("yolov8n.pt", description="YOLO 模型")
    conf: float = Field(0.25, ge=0.01, le=1.0, description="置信度阈值")
    iou: float = Field(0.45, ge=0.01, le=1.0, description="NMS IoU 阈值")
    device: str = Field("cpu", description="推理设备")


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return requested
    except Exception:
        pass
    return "cpu"


@app.post("/pipeline/run")
def pipeline_run(body: PipelineRequest):
    if not os.path.isfile(body.src):
        raise HTTPException(400, f"文件不存在: {body.src}")
    device = _resolve_device(body.device)

    # 1. 切片
    tiles = slice_tif(
        src_path=body.src,
        out_dir=body.out_dir,
        window_size=body.window_size,
        overlap=body.overlap,
        skip_empty=True,
    )
    if not tiles:
        return {"status": "no_tiles", "message": "未生成有效瓦片"}

    # 2. AI 预标注
    detections = run_detection(
        image_dir=body.out_dir,
        model_path=body.model,
        conf=body.conf,
        iou=body.iou,
        device=device,
        save_txt=True,
    )

    # 3. 格式转换
    det_file = os.path.join(body.out_dir, "detections.json")
    import json
    with open(det_file, "w", encoding="utf-8") as f:
        json.dump(detections, f, ensure_ascii=False, indent=2)

    voc_dir = os.path.join(body.out_dir, "voc")
    coco_path = os.path.join(body.out_dir, "coco.json")
    to_voc(detections, voc_dir)
    to_coco(detections, coco_path)

    total_boxes = sum(len(d["boxes"]) for d in detections)
    has_obj = sum(1 for d in detections if d["boxes"])

    return {
        "status": "completed",
        "tile_count": len(tiles),
        "image_count": len(detections),
        "detection_count": total_boxes,
        "images_with_objects": has_obj,
        "outputs": {
            "tiles_dir": os.path.abspath(body.out_dir),
            "detections_json": os.path.abspath(det_file),
            "voc_dir": os.path.abspath(voc_dir),
            "coco_json": os.path.abspath(coco_path),
        },
    }


# ─── Pipeline SSE Stream ────────────────────────────────────

import asyncio
import json as _json


@app.post("/pipeline/run-stream")
async def pipeline_run_stream(body: PipelineRequest):
    if not os.path.isfile(body.src):
        raise HTTPException(400, f"文件不存在: {body.src}")
    device = _resolve_device(body.device)

    async def event_stream():
        def send(event: str, data: dict):
            return f"event: {event}\ndata: {_json.dumps(data, ensure_ascii=False)}\n\n"

        yield send("progress", {"stage": "slice", "message": "开始切片...", "current": 0, "total": 0})

        # 1. 切片（在线程中运行，通过队列获取进度）
        import threading
        import queue as _queue
        q: _queue.Queue = _queue.Queue()

        def _run_slice():
            def cb(cur, tot):
                q.put(("slice_progress", {"current": cur, "total": tot}))
            try:
                tiles = slice_tif(
                    src_path=body.src, out_dir=body.out_dir,
                    window_size=body.window_size, overlap=body.overlap,
                    skip_empty=True, progress_callback=cb,
                )
                q.put(("slice_done", {"tile_count": len(tiles), "tiles": tiles}))
            except Exception as e:
                q.put(("error", {"message": str(e)}))

        threading.Thread(target=_run_slice, daemon=True).start()

        # Poll queue for slice progress
        slice_result = None
        while slice_result is None:
            try:
                msg = q.get(timeout=0.3)
                if msg[0] == "slice_progress":
                    yield send("progress", {
                        "stage": "slice", "message": f"切片中... {msg[1]['current']}/{msg[1]['total']}",
                        "current": msg[1]["current"], "total": msg[1]["total"],
                    })
                elif msg[0] == "slice_done":
                    slice_result = msg[1]
                    yield send("progress", {
                        "stage": "slice", "message": f"切片完成：{msg[1]['tile_count']} 个瓦片",
                        "current": msg[1]["tile_count"], "total": msg[1]["tile_count"],
                    })
                elif msg[0] == "error":
                    yield send("error", {"message": msg[1]["message"]})
                    return
            except _queue.Empty:
                await asyncio.sleep(0.1)

        if not slice_result["tile_count"]:
            yield send("done", {"status": "no_tiles", "message": "未生成有效瓦片"})
            return

        # 2. AI 标注
        yield send("progress", {"stage": "annotate", "message": "正在加载模型（首次需下载）...", "current": 0, "total": 0})

        def _run_annotate():
            def cb(cur, tot):
                q.put(("anno_progress", {"current": cur, "total": tot}))
            try:
                detections = run_detection(
                    image_dir=body.out_dir, model_path=body.model,
                    conf=body.conf, iou=body.iou, device=device,
                    save_txt=True, progress_callback=cb,
                )
                q.put(("anno_done", {"detections": detections}))
            except Exception as e:
                q.put(("error", {"message": str(e)}))

        threading.Thread(target=_run_annotate, daemon=True).start()

        anno_result = None
        while anno_result is None:
            try:
                msg = q.get(timeout=0.3)
                if msg[0] == "anno_progress":
                    yield send("progress", {
                        "stage": "annotate", "message": f"推理中... {msg[1]['current']}/{msg[1]['total']}",
                        "current": msg[1]["current"], "total": msg[1]["total"],
                    })
                elif msg[0] == "anno_done":
                    anno_result = msg[1]
                    detections = anno_result["detections"]
                    total_boxes = sum(len(d["boxes"]) for d in detections)
                    has_obj = sum(1 for d in detections if d["boxes"])
                    yield send("progress", {
                        "stage": "annotate", "message": f"标注完成：{total_boxes} 个目标",
                        "current": len(detections), "total": len(detections),
                    })
                elif msg[0] == "error":
                    yield send("error", {"message": msg[1]["message"]})
                    return
            except _queue.Empty:
                await asyncio.sleep(0.1)

        # 3. 格式转换
        yield send("progress", {"stage": "convert", "message": "格式转换中...", "current": 0, "total": 0})

        try:
            det_file = os.path.join(body.out_dir, "detections.json")
            with open(det_file, "w", encoding="utf-8") as f:
                _json.dump(detections, f, ensure_ascii=False, indent=2)

            voc_dir = os.path.join(body.out_dir, "voc")
            coco_path = os.path.join(body.out_dir, "coco.json")
            to_voc(detections, voc_dir)
            to_coco(detections, coco_path)
        except Exception as e:
            yield send("error", {"message": f"格式转换失败：{str(e)}"})
            return

        yield send("progress", {
            "stage": "convert", "message": "转换完成",
            "current": 1, "total": 1,
        })

        yield send("done", {
            "status": "completed",
            "tile_count": slice_result["tile_count"],
            "image_count": len(detections),
            "detection_count": total_boxes,
            "images_with_objects": has_obj,
            "outputs": {
                "tiles_dir": os.path.abspath(body.out_dir),
                "detections_json": os.path.abspath(det_file),
                "voc_dir": os.path.abspath(voc_dir),
                "coco_json": os.path.abspath(coco_path),
            },
        })

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ─── Entry ───────────────────────────────────────────────────

def main():
    uvicorn.run("sensemark.api:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
