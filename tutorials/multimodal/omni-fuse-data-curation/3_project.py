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

"""Step 3: Train the Omni-Fuse projection MLP and project concatenated expert embeddings."""

from __future__ import annotations

import json

from omnifuse_tutorial.stages import ProjectionTrainingStage
from utils import parse_config

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader import ParquetReader
from nemo_curator.stages.text.io.writer import ParquetWriter


def main() -> None:
    config = parse_config(__doc__)

    embeddings_data_dir = config.run_dir / "embeddings" / "data"
    parquet_files = sorted(embeddings_data_dir.glob("*.parquet")) if embeddings_data_dir.exists() else []
    if not parquet_files:
        msg = f"Missing embedding Parquet files under {embeddings_data_dir}. Run 2_embed.py or 1_2_parallel.py first."
        raise FileNotFoundError(msg)

    projection_data_dir = config.run_dir / "projection" / "data"

    # Read Step 2's expert embeddings from Parquet, train the projection MLP, and write projected Parquet.
    pipeline = Pipeline(
        name=f"{config.experiment_id}-3-project",
        description="Omni-Fuse step 3: Projection training",
        stages=[
            ParquetReader(file_paths=str(embeddings_data_dir), files_per_partition=len(parquet_files)),
            ProjectionTrainingStage(config),
            ParquetWriter(path=str(projection_data_dir), mode="overwrite"),
        ],
    )
    tasks = pipeline.run(executor=RayDataExecutor())
    if not tasks:
        msg = f"Curator pipeline {pipeline.name} produced no output tasks"
        raise RuntimeError(msg)

    final_task = tasks[-1]
    result = {
        "run_dir": str(config.run_dir),
        "projection_metrics_path": final_task._metadata.get("projection_metrics_path"),
        "projection_model_path": final_task._metadata.get("projection_model_path"),
        "projection_parquet_dir": str(projection_data_dir),
        "projection_parquet_files": list(final_task.data),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
