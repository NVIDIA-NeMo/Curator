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

"""Steps 1 & 2 (parallel): Stream sharded SNS and EEE across GPUs, then merge shard outputs."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omnifuse_tutorial.config import EMBEDDING_DIM
from omnifuse_tutorial.stages import EEEEmbeddingStage, PairManifestReaderStage, SNSStage
from utils import parse_config

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.resources import Resources
from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
from nemo_curator.stages.text.io.writer import JsonlWriter, ParquetWriter
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils.atomic_io import write_json_atomically

if TYPE_CHECKING:
    from omnifuse_tutorial.config import ExperimentConfig


def main() -> None:
    config = parse_config(__doc__)
    parallel = config.parallelism
    embeddings_data_dir = config.run_dir / "embeddings" / "data"

    # Fan out input records into shards, overlap SNS and EEE across GPU pools, and write shard Parquet files.
    pipeline = Pipeline(
        name=f"{config.experiment_id}-1-2-parallel-sns-eee",
        description="Omni-Fuse steps 1 & 2: sharded pipeline-parallel SNS and EEE",
        stages=[
            PairManifestReaderStage(config, sharded=True),
            SNSStage(
                config,
                resources=Resources(cpus=1.0, gpus=parallel.sns_gpus_per_worker),
                sharded=True,
                workers=parallel.sns_workers,
            ),
            EEEEmbeddingStage(
                config,
                resources=Resources(cpus=1.0, gpus=parallel.eee_gpus_per_worker),
                sharded=True,
                workers=parallel.eee_workers,
            ),
            ParquetWriter(path=str(embeddings_data_dir), mode="overwrite"),
        ],
    )

    started_at = datetime.now(UTC)
    started = time.perf_counter()
    tasks = pipeline.run(executor=RayDataExecutor()) or []

    # Merge shard manifests/errors and emit canonical metadata alongside the Parquet shards for Step 3.
    summary = {
        **_merge(config, tasks, embeddings_data_dir),
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    summary_path = config.run_dir / "parallelism" / "summary.json"
    write_json_atomically(summary_path, summary, indent=2, sort_keys=True)
    print(json.dumps({**summary, "summary_path": str(summary_path)}, indent=2, sort_keys=True))


def _merge(config: ExperimentConfig, tasks: list[Any], embeddings_data_dir: Path) -> dict[str, Any]:
    """Merge shard manifests/errors and write canonical SNS records and embedding metadata."""
    expected = tasks[0]._metadata.get("shard_count", len(tasks)) if tasks else 0
    indices = [task._metadata.get("shard_index") for task in tasks]
    if not tasks or len(indices) != expected or set(indices) != set(range(expected)):
        msg = f"Parallel output shards must be unique and complete, got {indices}"
        raise ValueError(msg)

    ordered = sorted(tasks, key=lambda task: task._metadata["shard_index"])

    # Merge per-shard SNS manifests using Curator's JsonlReaderStage and JsonlWriter.
    sns_dir = config.run_dir / "sns"
    manifest_paths = [str(task._metadata["sns_manifest_path"]) for task in ordered]
    manifest_df = JsonlReaderStage().read_data(manifest_paths, read_kwargs={"engine": "pandas", "dtype": False})
    sns_manifest_path = sns_dir / "manifest.jsonl"
    JsonlWriter(path=str(sns_dir), mode="ignore").write_data(
        DocumentBatch(dataset_name=config.experiment_id, data=manifest_df),
        str(sns_manifest_path),
    )

    # Merge per-shard EEE errors and write canonical errors.json.
    errors: list[dict[str, Any]] = []
    for task in ordered:
        errors += json.loads(Path(task._metadata["embedding_errors_path"]).read_text(encoding="utf-8"))
    embeddings_dir = config.run_dir / "embeddings"
    errors_path = embeddings_dir / "errors.json"
    write_json_atomically(errors_path, errors, indent=2, sort_keys=True)

    # Read shard Parquet files to emit canonical sns/records/ JSONL and embeddings/metadata.json.
    parquet_paths = [path for task in ordered for path in task.data]
    merged_df = ParquetReaderStage().read_data(parquet_paths)
    expert_cols = {
        f"{expert.replace('-', '_')}_{side}_embedding"
        for expert in config.eee.experts
        for side in ("raw", "annotation")
    }
    sns_records_dir = sns_dir / "records"
    records_df = merged_df.drop(columns=[col for col in expert_cols if col in merged_df.columns])
    JsonlWriter(path=str(sns_records_dir), mode="overwrite").process(
        DocumentBatch(dataset_name=config.experiment_id, data=records_df)
    )

    metadata = {
        "pair_ids": merged_df["pair_id"].tolist(),
        "modalities": merged_df["modality"].tolist(),
        "experts": list(config.eee.experts),
        "embedding_dim": EMBEDDING_DIM,
        "error_count": len(errors),
        "errors_path": str(errors_path),
        "parallel_shards": len(ordered),
    }
    metadata_path = embeddings_dir / "metadata.json"
    write_json_atomically(metadata_path, metadata, indent=2, sort_keys=True)

    parallel = config.parallelism
    return {
        "mode": "pipeline_parallel",
        "record_count": len(merged_df),
        "shard_count": len(ordered),
        "records_per_shard": parallel.records_per_shard,
        "sns_workers": parallel.sns_workers,
        "eee_workers": parallel.eee_workers,
        "embedding_error_count": len(errors),
        "sns_manifest_path": str(sns_manifest_path),
        "sns_records_dir": str(sns_records_dir),
        "embeddings_parquet_dir": str(embeddings_data_dir),
        "embeddings_parquet_files": parquet_paths,
        "embedding_errors_path": str(errors_path),
        "embedding_metadata_path": str(metadata_path),
    }


if __name__ == "__main__":
    main()
