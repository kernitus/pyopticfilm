# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

import numpy as np
import pytest

from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.image import ScanImage
from pyopticfilm.scan.geometry import compute_geometry
from pyopticfilm.scan.pipeline import ImagePipeline


@pytest.fixture
def gray_crop():
    geometry = replace(
        compute_geometry(3600, model=MODEL_7200),
        pixels=4,
        lines=3,
        line_bytes=6 * 2,
        optical_line_count=5,
        leading_lines=2,
        leading_pixels=1,
        shift_r=0,
        shift_g=0,
        shift_b=0,
        channels=1,
    )
    pixels = np.array(
        [
            [100, 200, 300, 400],
            [600, 700, 800, 900],
            [1100, 0, 1300, 1400],
        ],
        dtype=np.uint16,
    )
    wire = np.full((5, 6), 54321, dtype="<u2")
    wire[2:, 1:5] = pixels
    return geometry, wire.tobytes(), pixels


@pytest.mark.parametrize("mirror", [False, True])
def test_gray_assembly_preserves_raw_samples_and_crop(gray_crop, mirror, monkeypatch):
    geometry, raw, pixels = gray_crop
    monkeypatch.setattr(type(MODEL_7200), "mirror_x", mirror, raising=False)
    pipeline = ImagePipeline(MODEL_7200)

    image = pipeline.assemble(raw, geometry, expose_base=False)

    assert image.dtype == np.uint16
    np.testing.assert_array_equal(image, pixels[:, ::-1] if mirror else pixels)


def test_gray_assembly_shades_only_with_green_reference_columns(gray_crop):
    geometry, raw, _ = gray_crop
    pipeline = ImagePipeline(MODEL_7200)
    dark = np.array([[0, 100, 0], [0, 200, 0], [0, 800, 0], [0, 300, 0]], dtype=np.uint16)
    white = np.array(
        [[65535, 1100, 65535], [65535, 1200, 65535], [65535, 800, 65535], [65535, 400, 65535]], dtype=np.uint16
    )

    image = pipeline.assemble(raw, geometry, dark=dark, white=white, expose_base=False)

    # A bad green reference leaves only that column untouched.
    np.testing.assert_array_equal(image, [[0, 0, 300, 65535], [32768, 32768, 800, 65535], [65535, 0, 1300, 65535]])


def test_native_gray_scan_keeps_a_compatible_rgb_view():
    plane = np.arange(20, dtype=np.uint16).reshape(4, 5)

    image = ScanImage.from_gray(plane, dpi=3600, device_model=MODEL_7200.model)

    assert np.shares_memory(image.gray, plane)
    np.testing.assert_array_equal(image.gray, plane)
    assert image.ir is None
    assert np.shares_memory(image.rgb, plane)
    assert not image.rgb.flags.writeable
    np.testing.assert_array_equal(image.rgb, np.repeat(plane[..., None], 3, axis=2))


@pytest.mark.parametrize("gray", [False, True])
def test_scan_image_saves_native_samples_to_tiff(tmp_path, gray):
    tifffile = pytest.importorskip("tifffile")
    plane = np.arange(20, dtype=np.uint16).reshape(4, 5) * 317
    pixels = plane if gray else np.stack((plane, plane + 1, plane + 2), axis=-1)
    if gray:
        image = ScanImage.from_gray(plane, dpi=3600, device_model=MODEL_7200.model)
    else:
        image = ScanImage(pixels, 3600)
        assert image.gray is None

    path = image.save_tiff(tmp_path / "frame")

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.photometric == (tifffile.PHOTOMETRIC.MINISBLACK if gray else tifffile.PHOTOMETRIC.RGB)
        assert page.samplesperpixel == (1 if gray else 3)
        assert page.bitspersample == 16
        assert page.tags["XResolution"].value == (3600, 1)
        assert page.tags["YResolution"].value == (3600, 1)
        np.testing.assert_array_equal(page.asarray(), pixels)
