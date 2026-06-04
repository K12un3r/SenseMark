# SenseMark 技术栈

## 核心依赖

| 包名           | 版本   | 用途                         |
|----------------|--------|------------------------------|
| `rasterio`     | ≥1.3   | GeoTIFF 读写与元数据管理     |
| `numpy`        | ≥1.24  | 数组运算、空白瓦片检测       |
| `opencv-python`| ≥4.8   | 图像处理辅助                 |
| `ultralytics`  | ≥8.0   | YOLOv8 模型加载与推理        |
| `torch`        | ≥2.0   | 深度学习框架（ultralytics 依赖） |
| `fastapi`      | ≥0.100 | REST API 框架                |
| `uvicorn`      | ≥0.23  | ASGI 服务器                  |
| `pydantic`     | ≥2.0   | 请求/响应数据校验            |
| `tqdm`         | ≥4.65  | 进度条                       |
| `pytest`       | ≥7.4   | 单元测试与集成测试           |
| `httpx`        | ≥0.24  | API 测试 HTTP 客户端         |

## 选型理由

### rasterio vs GDAL 直接调用
rasterio 提供 Pythonic 的 API，封装了 GDAL 底层能力，对遥感专业学生更友好。
同时支持 windowed reading（按窗口读取），避免将超大 TIF 完整加载到内存。

### YOLOv8 (ultralytics)
- 当前工业界最主流的目标检测框架之一
- 预训练模型丰富（n/s/m/l/x 多尺度）
- 原生支持 VOC/COCO 格式导出

### FastAPI + SQLite
- FastAPI 是 Python 后端就业市场的热门技能
- SQLite 零配置，适合单机工程化管理
- WAL 模式支持读写并发

### 为什么不用数据库 ORM（如 SQLAlchemy）
该项目目标规模较小（单机、单用户），原生 sqlite3 足够简单、零学习成本，
且避免 ORM 带来的性能开销和额外依赖。

## Python 版本要求

Python ≥ 3.10（ultralytics 要求）
