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

"""Decode, measure and resize images on GPU."""

from __future__ import annotations

import contextlib
import math
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import cv2
import numpy as np
import torch
from loguru import logger
from nvidia import nvimgcodec
from PIL import Image

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.image.measurements import qr_area_ratio
from nemo_curator.stages.image.preprocess import decode_image_rgb
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import ImageBatch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

_CHUNK_PIXELS = 1 << 28  # native pixels decoded and measured together: about 1 GB of GPU memory
_TAPS = 128  # resize filter taps per axis: enough to shrink a 7,000-pixel side to 224
_QR_GRID = 32  # QR prefilter: threshold cells per image side
_QR_CROSSINGS = 3  # QR prefilter: finder-pattern crossings that send an image to the CPU detector

# Every kernel handles a whole chunk of images of different sizes in one launch. ``geometry`` holds one row per
# image: address, row stride, height, width, offset into ``gray``, crop top, crop left.
_KERNELS = cp.RawModule(
    code=r"""
#define GRAY(p) ((int)(((p)[0] * 9798 + (p)[1] * 19235 + (p)[2] * 3735 + 16384) >> 15))
#define DARK(x, y) (image[(long long)(y) * width + (x)] < cells[((y) * GRID / height) * GRID + (x) * GRID / width])

// The image that owns a row, counting rows across the chunk: the largest k with row_starts[k] <= row.
__device__ int owner(const long long* row_starts, const int count, const long long row) {
    int k = 0;
    for (int step = count; step > 0; step /= 2)
        while (k + step < count && row_starts[k + step] <= row) k += step;
    return k;
}

// One warp per image row, its 32 threads taking every 32nd pixel, so that a warp reads neighbouring bytes. Gray is
// cv2.COLOR_RGB2GRAY; the sums are of cv2.Laplacian(gray, ksize=1) and its square, as integers, so their variance
// is exact.
extern "C" __global__
void gray_laplacian(const long long* geometry, const long long* row_starts, const int count, unsigned char* gray,
                    unsigned long long* sums) {
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= row_starts[count]) return;
    const int k = owner(row_starts, count, row);
    const long long* g = geometry + 7 * k;
    const int height = (int)g[2], width = (int)g[3], y = (int)(row - row_starts[k]);
    // Borders reflect without repeating the edge pixel (cv2.BORDER_REFLECT_101).
    const unsigned char* centre = (const unsigned char*)g[0] + y * g[1];
    const unsigned char* above = (const unsigned char*)g[0] + (y > 0 ? y - 1 : (height > 1 ? 1 : 0)) * g[1];
    const unsigned char* below = (const unsigned char*)g[0] + (y + 1 < height ? y + 1 : (height > 1 ? height - 2 : 0)) * g[1];
    unsigned char* out = gray + g[4] + (long long)y * width;
    long long sum = 0, squares = 0;
    for (int x = threadIdx.x % 32; x < width; x += 32) {
        const int left = x > 0 ? x - 1 : (width > 1 ? 1 : 0);
        const int right = x + 1 < width ? x + 1 : (width > 1 ? width - 2 : 0);
        const int value = GRAY(centre + 3 * x);
        const int laplacian = GRAY(above + 3 * x) + GRAY(below + 3 * x) + GRAY(centre + 3 * left) + GRAY(centre + 3 * right) - 4 * value;
        out[x] = (unsigned char)value;
        sum += laplacian;
        squares += (long long)laplacian * laplacian;
    }
    for (int step = 16; step > 0; step /= 2) {  // add the warp's sums up into its first thread
        sum += __shfl_down_sync(0xffffffff, sum, step);
        squares += __shfl_down_sync(0xffffffff, squares, step);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&sums[2 * k], (unsigned long long)sum);
        atomicAdd(&sums[2 * k + 1], (unsigned long long)squares);
    }
}

// Weights of torch's antialiased bicubic filter (a = -0.5, support 2 * scale, normalised) for one output index.
__device__ void taps(const int in_size, const int out_index, const float scale, int* first, int* count, float* weights) {
    const float support = scale >= 1.0f ? 2.0f * scale : 2.0f;
    const float invscale = scale >= 1.0f ? (float)(1.0 / scale) : 1.0f;
    const float center = scale * (out_index + 0.5f);
    *first = max((int)(center - support + 0.5f), 0);
    *count = min((int)(center + support + 0.5f), in_size) - *first;
    const float offset = *first - center;
    float total = 0.0f;
    for (int j = 0; j < *count; ++j) {
        const double x = fabs((double)((j + offset + 0.5f) * invscale));
        const float w = (float)(x < 1.0 ? (1.5 * x - 2.5) * x * x + 1.0 : x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5 : 0.0);
        weights[j] = w;
        total += w;
    }
    if (total != 0.0f) for (int j = 0; j < *count; ++j) weights[j] /= total;
}

// One thread per output pixel: torchvision's Resize(size, bicubic, antialias) then CenterCrop(size).
extern "C" __global__
void resize_crop(const long long* geometry, const float* scales, const int count, const int size, unsigned char* out) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long area = (long long)size * size;
    const int k = (int)(thread / area);
    if (k >= count) return;
    const int pixel = (int)(thread % area);
    const long long* g = geometry + 7 * k;
    int y0, ny, x0, nx;
    float wy[TAPS], wx[TAPS];
    taps((int)g[2], pixel / size + (int)g[5], scales[2 * k], &y0, &ny, wy);
    taps((int)g[3], pixel % size + (int)g[6], scales[2 * k + 1], &x0, &nx, wx);
    float value[3] = {0.0f, 0.0f, 0.0f};
    for (int y = 0; y < ny; ++y) {
        const unsigned char* row = (const unsigned char*)g[0] + (y0 + y) * g[1] + 3 * x0;
        float line[3] = {0.0f, 0.0f, 0.0f};
        for (int x = 0; x < nx; ++x)
            for (int c = 0; c < 3; ++c) line[c] += row[3 * x + c] * wx[x];
        for (int c = 0; c < 3; ++c) value[c] += line[c] * wy[y];
    }
    for (int c = 0; c < 3; ++c) out[3 * thread + c] = (unsigned char)rintf(fminf(fmaxf(value[c], 0.0f), 255.0f));
}

// QR prefilter, step 1. One thread per threshold cell (GRID x GRID per image): a pixel is dark when it is below
// the midrange of its cell and the eight cells around it; flat neighbourhoods have no dark pixels.
extern "C" __global__
void qr_thresholds(const unsigned char* gray, const long long* geometry, const int count, unsigned char* thresholds) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int k = (int)(thread / (GRID * GRID));
    if (k >= count) return;
    const int cy = (int)(thread % (GRID * GRID)) / GRID, cx = (int)(thread % GRID);
    const long long* g = geometry + 7 * k;
    const int height = (int)g[2], width = (int)g[3];
    const int y0 = (max(cy - 1, 0) * height + GRID - 1) / GRID, y1 = (min(cy + 2, GRID) * height + GRID - 1) / GRID;
    const int x0 = (max(cx - 1, 0) * width + GRID - 1) / GRID, x1 = (min(cx + 2, GRID) * width + GRID - 1) / GRID;
    int lo = 255, hi = 0;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            const int value = gray[g[4] + (long long)y * width + x];
            lo = min(lo, value);
            hi = max(hi, value);
        }
    thresholds[thread] = hi - lo >= 48 ? (lo + hi + 1) / 2 : 0;
}

// Dark, light, dark, light, dark runs in proportion 1:1:3:1:1: a line through the centre of a QR finder
// pattern, at any rotation. Each run may be off by 0.7 of a module (ZXing allows 0.5).
__device__ bool finder_runs(const int* r) {
    const int total = r[0] + r[1] + r[2] + r[3] + r[4];
    const int slack = total * 7 / 10;
    return total >= 7 && abs(7 * r[0] - total) < slack && abs(7 * r[1] - total) < slack &&
           abs(7 * r[2] - 3 * total) < 3 * slack && abs(7 * r[3] - total) < slack && abs(7 * r[4] - total) < slack;
}

// QR prefilter, step 2. One thread per image row: count the places where the row crosses a finder pattern
// through its centre, confirmed by the same runs down the column (ZXing's finder-pattern test).
extern "C" __global__
void qr_finder_crossings(const unsigned char* gray, const long long* geometry, const long long* row_starts,
                         const int count, const unsigned char* thresholds, int* crossings) {
    const long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_starts[count]) return;
    const int k = owner(row_starts, count, row);
    const long long* g = geometry + 7 * k;
    const int height = (int)g[2], width = (int)g[3], y = (int)(row - row_starts[k]);
    const unsigned char* image = gray + g[4];
    const unsigned char* cells = thresholds + (long long)k * GRID * GRID;
    int r[5] = {0, 0, 0, 0, 0}, run = 0, found = 0;  // even runs are dark
    for (int x = 0; x <= width; ++x) {
        if (x < width && DARK(x, y)) {
            if (run & 1) ++run;
            ++r[run];
            continue;
        }
        if (run & 1) {
            if (x < width) ++r[run];
            continue;
        }
        if (run < 4) {
            if (x < width) ++r[++run];
            continue;
        }
        if (finder_runs(r)) {
            const int cx = x - r[4] - r[3] - r[2] / 2, total = r[0] + r[1] + r[2] + r[3] + r[4], limit = r[2];
            int v[5] = {0, 0, 0, 0, 0}, i = y, down = 0;
            while (i >= 0 && DARK(cx, i)) { ++v[2]; --i; }
            while (i >= 0 && !DARK(cx, i) && v[1] <= limit) { ++v[1]; --i; }
            while (i >= 0 && DARK(cx, i) && v[0] <= limit) { ++v[0]; --i; }
            for (i = y + 1; i < height && DARK(cx, i); ++i) { ++v[2]; ++down; }
            while (i < height && !DARK(cx, i) && v[3] <= limit) { ++v[3]; ++i; }
            while (i < height && DARK(cx, i) && v[4] <= limit) { ++v[4]; ++i; }
            const int vertical = v[0] + v[1] + v[2] + v[3] + v[4];
            // Same size both ways, and this row within a pixel of the middle of the column's centre run.
            found += finder_runs(v) && 5 * abs(vertical - total) < 2 * total && abs((2 * down - v[2] + 1) / 2) <= 1;
        }
        r[0] = r[2]; r[1] = r[3]; r[2] = r[4]; r[3] = 1; r[4] = 0; run = 3;
    }
    if (found) atomicAdd(&crossings[k], found);
}
""",
    options=(f"-DTAPS={_TAPS}", f"-DGRID={_QR_GRID}"),
)


def _blocks(threads: int) -> tuple[int]:
    return ((int(threads) + 255) // 256,)


def _chunks(items: Iterable, pixels: Callable[[object], int]) -> Iterator[list]:
    """Cut ``items`` into lists of at most ``_CHUNK_PIXELS`` native pixels (one item at least)."""
    chunk, total = [], 0
    for item in items:
        if chunk and total + pixels(item) > _CHUNK_PIXELS:
            yield chunk
            chunk, total = [], 0
        chunk.append(item)
        total += pixels(item)
    if chunk:
        yield chunk


@dataclass
class ImageGpuPreprocessStage(ProcessingStage[ImageBatch, ImageBatch]):
    """Decode ``image_bytes``, measure and resize on GPU, in one stage.

    GPU replacement for :class:`~nemo_curator.stages.image.preprocess.ImageDecodeStage`,
    :class:`~nemo_curator.stages.image.measurements.ImageMeasurementStage` and
    :class:`~nemo_curator.stages.image.preprocess.ImageResizeStage`: it writes the same metadata
    keys and leaves ``size`` x ``size`` uint8 RGB ``image_data`` for the embedding stage.

    JPEGs are decoded by nvImageCodec (Huffman decoding on ``cpu_threads`` threads, the rest on GPU)
    with libjpeg-turbo's chroma upsampling, so pixels differ from the CPU decoder by a few levels at
    most. Other formats, and files nvImageCodec refuses, are decoded by
    :func:`~nemo_curator.stages.image.preprocess.decode_image_rgb` on the same threads and uploaded.
    Sharpness and the resize are CUDA kernels over native-resolution pixels: on the same pixels
    sharpness equals the CPU stage and resized pixels are within a few levels.

    ``device_output=True`` leaves ``image_data`` on the GPU as torch tensors, for an embedding stage
    that runs in the same process; such a task cannot be sent to another worker.

    QR detection has no GPU implementation, so OpenCV's detector runs on the CPU threads and is the
    slowest step by far. ``qr_prefilter=True`` sends an image to it only if a GPU pass finds finder
    patterns; the others get an area of 0. That skips about two thirds of web images and, on 400,000 of
    them, kept 585 of the 587 the detector marks (all 125 with an area of 0.05 or more).
    """

    size: int = 224
    max_pixels: int = 25_000_000
    metrics: tuple[str, ...] = ("sharpness", "qr")
    qr_prefilter: bool = False
    device_output: bool = False
    num_gpus_per_worker: float = 0.25
    cpu_threads: int = 16
    name: str = "image_gpu_preprocess"

    def __post_init__(self) -> None:
        if set(self.metrics) - {"sharpness", "qr"}:
            message = "Supported image measurements are sharpness and qr"
            raise ValueError(message)
        self.resources = Resources(cpus=float(self.cpu_threads), gpus=self.num_gpus_per_worker)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def setup(self, _worker_metadata: object | None = None) -> None:
        cv2.setNumThreads(1)  # QR detection already runs on our own threads
        self._decoding = threading.Lock()
        self._pool = ThreadPoolExecutor(self.cpu_threads)
        self._decoder = nvimgcodec.Decoder(
            max_num_cpu_threads=self.cpu_threads,
            # The hardware JPEG engines and the default backend order were slower on web images.
            backends=[nvimgcodec.Backend(nvimgcodec.BackendKind.HYBRID_CPU_GPU)],
            # libjpeg-turbo's chroma upsampling (without it CLIP scores drift), and refuse truncated files
            # (NVJPEG_FLAGS_BITSTREAM_STRICT) as Pillow does instead of returning half an image.
            options=":fancy_upsampling=1 :extra_flags=4",
        )
        self._params = nvimgcodec.DecodeParams(apply_exif_orientation=True, color_spec=nvimgcodec.ColorSpec.SRGB)

    def process(self, task: ImageBatch) -> ImageBatch:
        try:
            return self._process(task)
        except cp.cuda.runtime.CUDARuntimeError:
            try:
                cp.cuda.runtime.deviceSynchronize()
            except cp.cuda.runtime.CUDARuntimeError:
                # nvJPEG now and then faults after a corrupt file, and every later CUDA call in this process
                # fails too. Exit so the executor starts a new worker and retries the task there.
                logger.error("CUDA fault in image preprocessing; exiting this worker so its task is retried")
                os._exit(1)
            raise

    def _process(self, task: ImageBatch) -> ImageBatch:
        images = task.data
        jpegs: list[tuple[int, bytes, nvimgcodec.CodeStream]] = []
        cpu_decodes: dict[int, Future] = {}
        for index, image in enumerate(images):
            raw, image.image_bytes, image.image_data = image.image_bytes, None, None
            image.metadata["image_decode_status"] = self._route(index, raw, jpegs, cpu_decodes)

        for chunk in _chunks(jpegs, lambda job: job[2].height * job[2].width):
            decoded = []
            with self._decoding:  # one batch at a time already uses every decode thread
                results = self._decoder.decode([stream for _, _, stream in chunk], params=self._params)
            for (index, raw, _), pixels in zip(chunk, results, strict=True):
                if pixels is None:  # refused by nvImageCodec: Pillow decides
                    cpu_decodes[index] = self._pool.submit(decode_image_rgb, raw)
                else:
                    decoded.append((index, pixels))
            self._measure(images, decoded)

        uploads = self._pillow_pixels(images, cpu_decodes)
        for chunk in _chunks(uploads, lambda item: item[1].shape[0] * item[1].shape[1]):
            self._measure(images, chunk)

        for image in images:
            self._annotate(image)
        return task

    def _route(self, index: int, raw: bytes | None, jpegs: list, cpu_decodes: dict[int, Future]) -> str:
        """Queue one file for nvImageCodec or for Pillow; return its decode status so far."""
        if raw is None:
            return "missing"
        with contextlib.suppress(Exception):  # not a file nvImageCodec can parse: Pillow decides
            stream = nvimgcodec.CodeStream(raw)
            if stream.height * stream.width > self.max_pixels:
                return "resource_limit"
            if stream.codec_name == "jpeg" and stream.num_channels in (1, 3):
                jpegs.append((index, raw, stream))
                return "pending"
        cpu_decodes[index] = self._pool.submit(decode_image_rgb, raw)
        return "pending"

    def _pillow_pixels(self, images: list, cpu_decodes: dict[int, Future]) -> list[tuple[int, np.ndarray]]:
        """Collect the CPU decodes; a failed one leaves its status on the image."""
        pixels = []
        for index, future in cpu_decodes.items():
            try:
                pixels.append((index, future.result()))
            except Image.DecompressionBombError:
                images[index].metadata["image_decode_status"] = "resource_limit"
            except MemoryError:
                raise
            except Exception:  # noqa: BLE001 - Pillow raises many exception types for corrupt files
                images[index].metadata["image_decode_status"] = "decode_error"
        return pixels

    def _measure(self, images: list, decoded: list[tuple[int, cp.ndarray]]) -> None:
        """Run the kernels over one chunk of (H, W, 3) uint8 images; leave results on each image."""
        if not decoded:
            return
        # A stream of our own: on the default stream this work would queue behind a model running in another
        # thread of the process, and every download here would wait for that model.
        with cp.cuda.Stream(non_blocking=True) as stream:
            self._measure_on_stream(images, [(index, cp.asarray(pixels)) for index, pixels in decoded])
            stream.synchronize()  # the decoded pixels are freed on return; no kernel may still read them

    def _measure_on_stream(self, images: list, decoded: list[tuple[int, cp.ndarray]]) -> None:
        count, size = len(decoded), self.size
        height, width = np.array([pixels.shape[:2] for _, pixels in decoded], dtype=np.int64).T
        offsets = np.concatenate([[0], np.cumsum(height * width)])
        # torchvision's Resize: the shorter side becomes ``size``, the longer one is truncated.
        new_h = np.where(height <= width, size, size * height // width)
        new_w = np.where(height <= width, size * width // height, size)
        geometry = np.stack(
            [
                [pixels.data.ptr for _, pixels in decoded],
                [pixels.strides[0] for _, pixels in decoded],
                height,
                width,
                offsets[:-1],
                np.round((new_h - size) / 2),
                np.round((new_w - size) / 2),
            ],
            axis=1,
        ).astype(np.int64)
        scales = np.stack([height / new_h.astype(np.float32), width / new_w.astype(np.float32)], axis=1)
        # Resizing the shorter side first can blow up extreme aspect ratios (1x100000 -> 224x22.4M).
        fits = (new_h * new_w <= self.max_pixels) & (4 * scales.max(axis=1) + 2 <= _TAPS)

        table, rows = cp.asarray(geometry), cp.asarray(np.concatenate([[0], np.cumsum(height)]))
        n = np.int32(count)
        if self.metrics:
            gray = cp.empty(int(offsets[-1]), dtype=cp.uint8)
            sums = cp.zeros((count, 2), dtype=cp.uint64)
            _KERNELS.get_function("gray_laplacian")(_blocks(32 * height.sum()), (256,), (table, rows, n, gray, sums))
        if fits.any():
            small = cp.empty((int(fits.sum()), size, size, 3), dtype=cp.uint8)
            arguments = (cp.asarray(geometry[fits]), cp.asarray(scales[fits].astype(np.float32)), np.int32(len(small)))
            _KERNELS.get_function("resize_crop")(_blocks(small.size // 3), (256,), (*arguments, np.int32(size), small))
        detect = np.full(count, "qr" in self.metrics)
        if detect.any() and self.qr_prefilter:
            thresholds = cp.empty(count * _QR_GRID * _QR_GRID, dtype=cp.uint8)
            crossings = cp.zeros(count, dtype=cp.int32)
            _KERNELS.get_function("qr_thresholds")(_blocks(thresholds.size), (256,), (gray, table, n, thresholds))
            _KERNELS.get_function("qr_finder_crossings")(
                _blocks(height.sum()), (256,), (gray, table, rows, n, thresholds, crossings)
            )
            detect = cp.asnumpy(crossings) >= _QR_CROSSINGS

        host_sums = cp.asnumpy(sums).view(np.int64) if self.metrics else None
        for k, (index, _) in enumerate(decoded):
            h, w = int(height[k]), int(width[k])
            images[index].metadata.update(image_decode_status="ok", image_width=w, image_height=h)
            if "sharpness" in self.metrics:
                mean = int(host_sums[k, 0]) / (h * w)
                images[index].metadata["image_sharpness_score"] = int(host_sums[k, 1]) / (h * w) - mean * mean
            if "qr" in self.metrics:
                images[index].metadata["image_qr_area_ratio"] = (
                    self._pool.submit(qr_area_ratio, cp.asnumpy(gray[offsets[k] : offsets[k + 1]]).reshape(h, w))
                    if detect[k]
                    else 0.0
                )
        if fits.any():
            resized = torch.as_tensor(small, device="cuda") if self.device_output else cp.asnumpy(small)
            for (index, _), pixels in zip(
                [item for item, ok in zip(decoded, fits, strict=True) if ok], resized, strict=True
            ):
                images[index].image_data = pixels

    def _annotate(self, image: object) -> None:
        """Turn the measurements left by ``_measure`` into the CPU stages' scores and statuses."""
        metadata = image.metadata
        decoded = metadata["image_decode_status"] == "ok"
        if metadata["image_decode_status"] == "pending":  # no decoder produced pixels
            metadata["image_decode_status"] = "decode_error"
        failed = "compute_error" if decoded else "decode_error"
        if not decoded:
            metadata.update(image_width=None, image_height=None)
        if "sharpness" in self.metrics:
            value = metadata.get("image_sharpness_score") if decoded else None
            good = value is not None and math.isfinite(value)
            metadata.update(
                image_sharpness_score=value if good else None, image_sharpness_status="ok" if good else failed
            )
        if "qr" in self.metrics:
            ratio = metadata.get("image_qr_area_ratio") if decoded else None
            if isinstance(ratio, Future):
                try:
                    ratio = ratio.result()
                except (cv2.error, ValueError, TypeError, FloatingPointError):
                    ratio = None
            metadata.update(image_qr_area_ratio=ratio, image_qr_status="ok" if ratio is not None else failed)
        resized = image.image_data is not None
        metadata["image_resize_status"] = "ok" if resized else "resource_limit" if decoded else "missing"
