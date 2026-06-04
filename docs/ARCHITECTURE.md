# SenseMark 架构文档

## 系统架构

```
┌──────────────────────────────────────────────────────┐
│                    Web 前端 (frontend/)                │
│               HTML5 + CSS3 + Vanilla JS              │
├──────────────────────────────────────────────────────┤
│                   FastAPI (api.py)                    │
│              REST API + Static Files                 │
├────────┬────────┬────────┬──────────┬───────────────┤
│ Slicer │Annotator│Converter│Database │  CLI (main)   │
├────────┴────────┴────────┴──────────┴───────────────┤
│         rasterio / ultralytics / uvicorn             │
├──────────────────────────────────────────────────────┤
│                      SQLite                          │
└──────────────────────────────────────────────────────┘
```

## 模块职责

### Slicer（切片引擎）— `slicer.py`
- 使用 rasterio 按窗口读取超大 GeoTIFF，避免整图加载到内存
- 滑动窗口遍历，`stride = window_size - overlap`
- `multiprocessing.Pool` 并行写出瓦片
- 自动跳过近空白瓦片（采样第一波段，零值比例 > 阈值则跳过）
- 单波段影像自动复制为 3 通道，输出 PNG 格式以保证 OpenCV/YOLO 兼容

### Annotator（AI 预标注）— `annotator.py`
- 封装 ultralytics YOLO 模型的 predict 接口
- 返回结构化检测结果：boxes (xyxy), scores, classes, class_names
- 支持 CPU / CUDA / MPS 多种推理后端

### Converter（格式转换）— `converter.py`
- `to_voc()`: YOLO 检测结果 → PASCAL VOC XML（每张图一个 `.xml`）
- `to_coco()`: YOLO 检测结果 → COCO JSON（images + annotations + categories）
- 类别名称自动收集，可手动指定

### Database（数据层）— `database.py`
- 6 张核心表：

```
project ──< image ──< tile_task ──< tile
              │
              └──< annotation_task ──< detection
```

- 外键级联删除，WAL 模式提升读写并发
- 零 ORM 依赖，直接使用 `sqlite3` 标准库

### API（服务层）— `api.py`
- FastAPI 异步框架，lifespan 事件自动建表
- 挂载 `frontend/` 目录作为 Web 前端
- CORS 全开放（开发模式），`/` 根路径直接返回管理界面

### CLI（入口）— `main.py`
- 子命令：`slice` | `annotate` | `convert` | `pipeline` | `serve`
- `pipeline` 一键串联三阶段，出错即停

### Web 前端 — `frontend/`
- 侧边栏导航：项目列表、新建项目、使用帮助
- 项目详情：图像注册、流水线参数配置与执行
- SSE（Server-Sent Events，服务端推送事件）实时进度展示（切片→AI 标注→格式转换）
- Canvas（画布）绘制检测框可视化
- 系统文件对话框集成
- 零前端构建工具，直接由 FastAPI 托管
