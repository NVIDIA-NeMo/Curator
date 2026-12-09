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

"""Annotate images that live inside TARs, located by a Parquet catalog.

Each catalog row says where one image is: TAR path, byte offset and byte size.
The pipeline fetches images with ranged reads, decodes and measures them on CPU
(or on GPU with ``--gpu-preprocess``), and writes one row per input image with CLIP
embedding, aesthetic and NSFW scores.
No image is dropped: failures keep their row with null scores and a status.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.image.embedders.clip_embedder import ImageEmbeddingStage
from nemo_curator.stages.image.filters.aesthetic_filter import ImageAestheticFilterStage
from nemo_curator.stages.image.filters.nsfw_filter import ImageNSFWFilterStage
from nemo_curator.stages.image.gpu_preprocess import ImageGpuPreprocessStage
from nemo_curator.stages.image.io.convert import ConvertImageBatchToDocumentBatchStage
from nemo_curator.stages.image.io.tar_range_reader import ImageTarRangeReader
from nemo_curator.stages.image.measurements import ImageMeasurementStage
from nemo_curator.stages.image.preprocess import ImageDecodeStage, ImageResizeStage
from nemo_curator.stages.text.io.reader.parquet import ParquetReader
from nemo_curator.stages.text.io.writer.parquet import ParquetWriter
from nemo_curator.tasks import ImageBatch
from nemo_curator.utils.performance_utils import StagePerfStats


@dataclass
class _OneActorStage(ProcessingStage[ImageBatch, ImageBatch]):
    """Run consecutive GPU stages in one actor.

    Every GPU then gets the same mix of decode and model work, and pixels cross no process boundary.
    """

    stages: tuple[ProcessingStage, ...] = ()
    name: str = "image_gpu_chain"

    def __post_init__(self) -> None:
        self.resources = self.stages[0].resources

    def setup(self, worker_metadata: object | None = None) -> None:
        for stage in self.stages:
            stage.setup(worker_metadata)

    def process(self, task: ImageBatch) -> ImageBatch:
        for stage in self.stages:
            start = time.perf_counter()
            task = stage.process(task)
            task.add_stage_perf(
                StagePerfStats(
                    stage.name, process_time=time.perf_counter() - start, num_items_processed=len(task.data)
                )
            )
        return task


def _gpu_stages(args: argparse.Namespace) -> list[ProcessingStage]:
    """Decode, measure, resize, embed and score in ``gpu_workers_per_gpu`` actors on every GPU."""
    share = 1 / args.gpu_workers_per_gpu
    models = {
        "model_dir": args.model_dir,
        "num_gpus_per_worker": share,
        "model_inference_batch_size": args.images_per_batch,
    }
    chain = _OneActorStage(
        stages=(
            ImageGpuPreprocessStage(
                num_gpus_per_worker=share,
                cpu_threads=args.gpu_cpu_threads,
                metrics=tuple(args.metrics),
                qr_prefilter=args.qr_prefilter,
                device_output=True,  # the models run in the same actor
            ),
            ImageEmbeddingStage(**models, remove_image_data=True, half_precision=args.half_precision),
            # score_threshold=None annotates every image instead of filtering.
            ImageAestheticFilterStage(**models, score_threshold=None),
            ImageNSFWFilterStage(**models, score_threshold=None),
        ),
    )
    return [chain.with_(num_workers=args.gpu_workers_per_gpu * torch.cuda.device_count())]


def _cpu_then_gpu_stages(args: argparse.Namespace) -> list[ProcessingStage]:
    cpu = {"num_workers": args.cpu_workers}
    return [
        # Decode, measure and shrink on CPU so GPUs only receive 224x224 uint8 pixels.
        ImageDecodeStage().with_(**cpu),
        ImageMeasurementStage(metrics=tuple(args.metrics)).with_(**cpu),
        ImageResizeStage().with_(**cpu),
        ImageEmbeddingStage(
            model_dir=args.model_dir,
            num_gpus_per_worker=0.5,
            model_inference_batch_size=128,
            remove_image_data=True,
        ).with_(num_workers=args.clip_workers),
        # score_threshold=None annotates every image instead of filtering.
        ImageAestheticFilterStage(
            model_dir=args.model_dir,
            num_gpus_per_worker=0.25,
            model_inference_batch_size=128,
            score_threshold=None,
        ),
        ImageNSFWFilterStage(
            model_dir=args.model_dir,
            num_gpus_per_worker=0.25,
            model_inference_batch_size=128,
            score_threshold=None,
        ),
    ]


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    columns = {
        "tar_column": args.tar_column,
        "offset_column": args.offset_column,
        "size_column": args.size_column,
        "id_column": args.id_column,
    }
    storage_options = {"client_kwargs": {"endpoint_url": args.endpoint_url}} if args.endpoint_url else {}
    return Pipeline(
        name="image_tar_enrichment",
        stages=[
            ParquetReader(file_paths=args.input, fields=list(columns.values())),
            ImageTarRangeReader(
                **columns,
                storage_options=storage_options,
                fetch_workers=args.fetch_workers,
                images_per_batch=args.images_per_batch,
                max_gap_bytes=args.max_gap_bytes,
            ),
            *(_gpu_stages(args) if args.gpu_preprocess else _cpu_then_gpu_stages(args)),
            ConvertImageBatchToDocumentBatchStage(
                fields=["image_id", "metadata", "embedding", "aesthetic_score", "nsfw_score"]
            ),
            ParquetWriter(path=args.output, write_kwargs={"compression": "zstd"}),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Catalog Parquet file or directory")
    parser.add_argument("--output", required=True, help="Output directory for annotated Parquet")
    parser.add_argument("--model-dir", required=True, help="Directory holding the CLIP, aesthetic and NSFW weights")
    parser.add_argument("--endpoint-url", help="S3-compatible endpoint; credentials come from the AWS environment")
    parser.add_argument("--tar-column", default="tar_path")
    parser.add_argument("--offset-column", default="byte_offset")
    parser.add_argument("--size-column", default="byte_size")
    parser.add_argument("--id-column", default="image_id")
    # CPU defaults fit one node with ~110 CPUs; scale them with the cluster.
    parser.add_argument("--fetch-workers", type=int, default=64, help="Concurrent ranged reads")
    parser.add_argument("--images-per-batch", type=int, default=128, help="Images per ranged read and per task")
    parser.add_argument("--cpu-workers", type=int, default=76, help="Decode/measurement/resize workers")
    parser.add_argument("--clip-workers", type=int, help="CLIP actors, half a GPU each (default: fill the node)")
    parser.add_argument("--max-gap-bytes", type=int, default=4 * 1024**2, help="Largest gap one ranged read may span")
    parser.add_argument("--metrics", nargs="+", default=["sharpness", "qr"], choices=["sharpness", "qr"])
    # GPU decode, measurement and resize (needs nvImageCodec and CuPy): each actor holds the whole GPU chain.
    parser.add_argument("--gpu-preprocess", action="store_true", help="Decode, measure and resize on GPU")
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=6, help="GPU chains per GPU")
    parser.add_argument("--gpu-cpu-threads", type=int, default=4, help="Decode threads (and CPUs) per GPU chain")
    parser.add_argument("--qr-prefilter", action="store_true", help="Run QR detection only where a GPU pass sees one")
    parser.add_argument("--half-precision", action="store_true", help="Run CLIP in FP16 (GPU chain only)")
    args = parser.parse_args()
    if args.clip_workers is None:
        # Half a GPU per CLIP actor; the aesthetic and NSFW heads share the last half GPU.
        args.clip_workers = max(1, 2 * torch.cuda.device_count() - 1)

    client = RayClient()
    client.start()
    try:
        start = time.perf_counter()
        build_pipeline(args).run(executor=RayDataExecutor())
        print(f"Finished in {time.perf_counter() - start:.1f}s; output in {args.output}")
    finally:
        client.stop()


if __name__ == "__main__":
    main()
