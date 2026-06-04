"""
超大 TIF 遥感影像滑动窗口切片模块。

支持重叠窗口、多进程并行、GeoTIFF 元数据保留。
"""

import argparse
import os
from multiprocessing import Pool, cpu_count
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin
from tqdm import tqdm


def _validate_window(
    col_off: int,
    row_off: int,
    win_w: int,
    win_h: int,
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """将窗口裁剪到图像边界内，若退化到无效窗口则返回 (0,0,0,0)。"""
    x2 = min(col_off + win_w, img_w)
    y2 = min(row_off + win_h, img_h)
    if x2 <= col_off or y2 <= row_off:
        return 0, 0, 0, 0
    return col_off, row_off, x2 - col_off, y2 - row_off


def _save_tile(
    src_path: str,
    out_dir: str,
    col: int,
    row: int,
    window: Window,
) -> str:
    """保存单个瓦片为 GeoTIFF，返回输出路径。单波段自动扩展为 3 通道以兼容 YOLO。"""
    with rasterio.open(src_path) as src:
        data = src.read(window=window)
        if data.shape[0] == 1:
            data = np.repeat(data, 3, axis=0)
        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(
            height=window.height,
            width=window.width,
            count=data.shape[0],
            transform=transform,
        )
        fname = f"{os.path.splitext(os.path.basename(src_path))[0]}_r{row}_c{col}.png"
        out_path = os.path.join(out_dir, fname)
        profile.update(driver="PNG", dtype="uint8")
        # 归一化到 uint8
        if data.dtype == np.uint16:
            data = (data.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        elif data.dtype != np.uint8:
            dmin, dmax = data.min(), data.max()
            if dmax > dmin:
                data = ((data.astype(np.float32) - dmin) / (dmax - dmin) * 255).astype(np.uint8)
            else:
                data = np.zeros_like(data, dtype=np.uint8)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data)
    return out_path


def _worker(args: Tuple[str, str, int, int, Window]) -> str:
    """多进程 worker 函数。"""
    src_path, out_dir, col, row, window = args
    return _save_tile(src_path, out_dir, col, row, window)


def slice_tif(
    src_path: str,
    out_dir: str,
    window_size: int = 512,
    overlap: int = 64,
    num_workers: int = 0,
    skip_empty: bool = True,
    empty_thresh: float = 0.98,
    progress_callback=None,
) -> List[str]:
    """
    滑动窗口切片主函数。

    Args:
        src_path: 输入 GeoTIFF 路径。
        out_dir: 输出瓦片目录。
        window_size: 窗口边长（像素）。
        overlap: 相邻窗口重叠像素数。
        num_workers: 并行进程数，0 表示 CPU 核心数。
        skip_empty: 是否跳过近空白瓦片。
        empty_thresh: 空白判定阈值（0-1），超过该比例的像素为零值时跳过。
        progress_callback: 可选的进度回调，签名为 f(current, total)。

    Returns:
        所有输出瓦片路径列表。
    """
    os.makedirs(out_dir, exist_ok=True)
    if num_workers <= 0:
        num_workers = cpu_count()

    with rasterio.open(src_path) as src:
        img_w, img_h = src.width, src.height
        bands = src.count

    stride = window_size - overlap
    if stride <= 0:
        raise ValueError(f"overlap ({overlap}) must be less than window_size ({window_size})")

    tasks: List[Tuple[str, str, int, int, Window]] = []
    row = 0
    y = 0
    while y < img_h:
        col = 0
        x = 0
        while x < img_w:
            cx, cy, w, h = _validate_window(x, y, window_size, window_size, img_w, img_h)
            if w > 0 and h > 0:
                win = Window(cx, cy, w, h)
                if skip_empty:
                    # 快速采样检查：只读第一个波段
                    with rasterio.open(src_path) as src:
                        sample = src.read(1, window=win)
                    zero_ratio = np.count_nonzero(sample == 0) / (w * h)
                    if zero_ratio < empty_thresh:
                        tasks.append((src_path, out_dir, col, row, win))
                else:
                    tasks.append((src_path, out_dir, col, row, win))
            col += 1
            x += stride
        row += 1
        y += stride

    total = len(tasks)
    if num_workers > 1 and total > 1:
        n_procs = min(num_workers, total)
        with Pool(n_procs) as pool:
            if progress_callback:
                results = []
                for i, r in enumerate(pool.imap(_worker, tasks)):
                    results.append(r)
                    progress_callback(i + 1, total)
            else:
                results = list(tqdm(pool.imap(_worker, tasks), total=total, desc="Slicing", unit="tile"))
    else:
        if progress_callback:
            results = []
            for i, t in enumerate(tasks):
                results.append(_worker(t))
                progress_callback(i + 1, total)
        else:
            results = [_worker(t) for t in tqdm(tasks, desc="Slicing", unit="tile")]

    return results


def main():
    parser = argparse.ArgumentParser(description="SenseMark TIF 切片工具")
    parser.add_argument("src", help="输入 GeoTIFF 路径")
    parser.add_argument("-o", "--out-dir", default="tiles", help="输出目录 (默认: tiles)")
    parser.add_argument("-s", "--window-size", type=int, default=512, help="窗口边长 (默认: 512)")
    parser.add_argument("--overlap", type=int, default=64, help="重叠像素 (默认: 64)")
    parser.add_argument("-w", "--workers", type=int, default=0, help="并行进程数 (默认: CPU 核心数)")
    parser.add_argument("--keep-empty", action="store_true", help="保留近空白瓦片")
    args = parser.parse_args()

    results = slice_tif(
        src_path=args.src,
        out_dir=args.out_dir,
        window_size=args.window_size,
        overlap=args.overlap,
        num_workers=args.workers,
        skip_empty=not args.keep_empty,
    )
    print(f"完成：共生成 {len(results)} 个瓦片 -> {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
