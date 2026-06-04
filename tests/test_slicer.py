"""测试 TIF 切片模块。"""

import os
import tempfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sensemark.slicer import slice_tif, _validate_window


@pytest.fixture
def sample_tif():
    """创建一个 1024x1024 3 波段测试 GeoTIFF。"""
    data = np.random.randint(0, 255, (3, 1024, 1024), dtype=np.uint8)
    transform = from_origin(120.0, 30.0, 0.5, 0.5)
    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
        path = f.name
    with rasterio.open(
        path, "w",
        driver="GTiff",
        width=1024, height=1024, count=3,
        dtype="uint8",
        transform=transform,
        crs="EPSG:4326",
    ) as dst:
        dst.write(data)
    yield path
    os.unlink(path)


class TestValidateWindow:
    def test_full_window(self):
        assert _validate_window(0, 0, 512, 512, 1024, 1024) == (0, 0, 512, 512)

    def test_partial_window(self):
        assert _validate_window(900, 900, 512, 512, 1024, 1024) == (900, 900, 124, 124)

    def test_out_of_bounds(self):
        assert _validate_window(2000, 0, 512, 512, 1024, 1024) == (0, 0, 0, 0)


class TestSliceTif:
    def test_basic_slice(self, sample_tif):
        out_dir = tempfile.mkdtemp()
        results = slice_tif(sample_tif, out_dir, window_size=512, overlap=0, num_workers=1)
        assert len(results) == 4
        for p in results:
            assert os.path.isfile(p)

    def test_overlap_slice(self, sample_tif):
        out_dir = tempfile.mkdtemp()
        results = slice_tif(sample_tif, out_dir, window_size=512, overlap=64, num_workers=1)
        assert len(results) >= 4

    def test_output_geotiff_meta(self, sample_tif):
        out_dir = tempfile.mkdtemp()
        results = slice_tif(sample_tif, out_dir, window_size=256, overlap=0, num_workers=1)
        with rasterio.open(results[0]) as src:
            assert src.count == 3
            assert src.crs is not None

    def test_invalid_overlap(self, sample_tif):
        with pytest.raises(ValueError):
            slice_tif(sample_tif, tempfile.mkdtemp(), window_size=256, overlap=300)
