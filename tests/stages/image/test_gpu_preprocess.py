# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import io
import os

import cv2
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cupy")
pytest.importorskip("nvidia.nvimgcodec")

from nemo_curator.stages.image.gpu_preprocess import _KERNELS, ImageGpuPreprocessStage
from nemo_curator.stages.image.measurements import ImageMeasurementStage
from nemo_curator.stages.image.preprocess import ImageDecodeStage, ImageResizeStage
from nemo_curator.tasks import ImageBatch, ImageObject

pytestmark = pytest.mark.gpu


def _encode(pixels: np.ndarray, fmt: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=fmt, **options)
    return buffer.getvalue()


def _payloads() -> dict[str, bytes | None]:
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 200, 300 * 400 * 3).reshape(300, 400, 3)
    photo = (ramp + rng.integers(0, 40, (300, 400, 3))).astype(np.uint8)
    rotated = Image.Exif()
    rotated[0x0112] = 6
    code = np.kron(cv2.QRCodeEncoder.create().encode("packed storage"), np.ones((8, 8), dtype=np.uint8))
    poster = np.full((400, 600), 255, dtype=np.uint8)
    poster[40 : 40 + code.shape[0], 60 : 60 + code.shape[1]] = code
    return {
        # GPU decode
        "444.jpg": _encode(photo, "JPEG", quality=92, subsampling=0),
        "420.jpg": _encode(photo, "JPEG", quality=92, subsampling=2),
        "gray.jpg": _encode(photo[..., 0], "JPEG", quality=92),
        "rotated.jpg": _encode(photo, "JPEG", quality=92, subsampling=0, exif=rotated),
        "progressive.jpg": _encode(photo, "JPEG", quality=92, progressive=True),
        "large.jpg": _encode(np.kron(photo, np.ones((9, 9, 1), dtype=np.uint8)), "JPEG", quality=92),
        # CPU decode, GPU measurement and resize
        "alpha.png": _encode(np.dstack([photo, np.full((300, 400), 128, dtype=np.uint8)]), "PNG"),
        "qr.png": _encode(poster, "PNG"),
        "pixel.png": _encode(photo[:1, :1], "PNG"),
        "thin.png": _encode(photo[:1].repeat(8, axis=1)[:, :3000], "PNG"),
        # no pixels
        "corrupt.jpg": b"\xff\xd8\xff not a jpeg",
        "truncated.jpg": _encode(photo, "JPEG", quality=92)[:6000],
        "missing": None,
    }


def _batch() -> ImageBatch:
    return ImageBatch(
        dataset_name="test",
        data=[ImageObject(image_id=name, image_bytes=raw) for name, raw in _payloads().items()],
    )


@pytest.mark.parametrize("qr_prefilter", [False, True])
def test_matches_cpu_stages(qr_prefilter: bool) -> None:
    cpu = _batch()
    for stage in (ImageDecodeStage(), ImageMeasurementStage(), ImageResizeStage()):
        cpu = stage.process(cpu)
    stage = ImageGpuPreprocessStage(qr_prefilter=qr_prefilter, cpu_threads=4)
    stage.setup()
    gpu = stage.process(_batch())

    for want, got in zip(cpu.data, gpu.data, strict=True):
        name, nvjpeg = want.image_id, want.image_id.endswith(".jpg")
        assert got.image_bytes is None
        for key in ("image_decode_status", "image_width", "image_height", "image_sharpness_status", "image_qr_status"):
            assert got.metadata[key] == want.metadata[key], (name, key)
        assert got.metadata["image_resize_status"] == want.metadata["image_resize_status"], name
        assert got.metadata["image_qr_area_ratio"] == pytest.approx(want.metadata["image_qr_area_ratio"], abs=1e-3), (
            name
        )
        if want.metadata["image_sharpness_score"] is None:
            assert got.metadata["image_sharpness_score"] is None, name
        else:
            # On the same pixels sharpness is exact; the GPU decoder's pixels differ from libjpeg-turbo's by a level or two.
            tolerance = 0.01 if nvjpeg else 1e-9
            assert got.metadata["image_sharpness_score"] == pytest.approx(
                want.metadata["image_sharpness_score"], rel=tolerance, abs=1e-9
            ), name
        if want.image_data is None:
            assert got.image_data is None, name
        else:
            difference = np.abs(got.image_data.astype(np.int16) - want.image_data.astype(np.int16))
            assert got.image_data.shape == (224, 224, 3), name
            assert got.image_data.dtype == np.uint8, name
            assert difference.mean() < (0.2 if nvjpeg else 0.1), name
            assert difference.max() <= 4, name

    statuses = {image.image_id: image.metadata for image in gpu.data}
    assert statuses["qr.png"]["image_qr_area_ratio"] > 0.05
    assert statuses["thin.png"]["image_resize_status"] == "resource_limit"
    assert statuses["corrupt.jpg"]["image_decode_status"] == "decode_error"
    assert statuses["missing"]["image_decode_status"] == "missing"


def test_device_output_holds_the_same_pixels() -> None:
    import torch

    host, device = (ImageGpuPreprocessStage(metrics=(), device_output=flag) for flag in (False, True))
    host.setup()
    device.setup()
    for want, got in zip(host.process(_batch()).data, device.process(_batch()).data, strict=True):
        if want.image_data is None:
            assert got.image_data is None, want.image_id
        else:
            assert got.image_data.is_cuda, want.image_id
            assert torch.equal(got.image_data.cpu(), torch.from_numpy(want.image_data)), want.image_id


def test_gray_matches_opencv_on_every_colour() -> None:
    import cupy as cp

    values = np.arange(256, dtype=np.uint8)
    colours = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(4096, 4096, 3)
    pixels = cp.asarray(colours)
    geometry = cp.asarray(np.array([[pixels.data.ptr, pixels.strides[0], 4096, 4096, 0, 0, 0]], dtype=np.int64))
    gray, sums = cp.empty(4096 * 4096, dtype=cp.uint8), cp.zeros((1, 2), dtype=cp.uint64)
    rows = cp.asarray(np.array([0, 4096], dtype=np.int64))
    # One warp of 32 threads per row.
    _KERNELS.get_function("gray_laplacian")((4096 * 32 // 256,), (256,), (geometry, rows, np.int32(1), gray, sums))
    expected = cv2.cvtColor(colours, cv2.COLOR_RGB2GRAY)
    assert np.array_equal(cp.asnumpy(gray).reshape(4096, 4096), expected)
    laplacian = cv2.Laplacian(expected, cv2.CV_64F, ksize=1)
    assert cp.asnumpy(sums).view(np.int64).tolist() == [[int(laplacian.sum()), int((laplacian**2).sum())]]


def test_exits_the_worker_when_cuda_is_unusable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cupy as cp

    def fault(*_args: object) -> None:
        raise cp.cuda.runtime.CUDARuntimeError(700)

    stage = ImageGpuPreprocessStage()
    stage.setup()
    monkeypatch.setattr(stage, "_measure", fault)
    codes: list[int] = []
    monkeypatch.setattr(os, "_exit", codes.append)

    with pytest.raises(cp.cuda.runtime.CUDARuntimeError):  # CUDA still answers: an ordinary error
        stage.process(_batch())
    assert codes == []

    monkeypatch.setattr(cp.cuda.runtime, "deviceSynchronize", fault)
    with pytest.raises(cp.cuda.runtime.CUDARuntimeError):  # only because os._exit is patched out here
        stage.process(_batch())
    assert codes == [1]
