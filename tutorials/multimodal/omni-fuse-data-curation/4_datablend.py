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

"""Step 4: Rank projected records by query similarity and export the datablend."""

from __future__ import annotations

import json

from omnifuse_tutorial.stages import DatablendRankingStage
from utils import parse_config

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader import ParquetReader
from nemo_curator.stages.text.io.writer import JsonlWriter


def main() -> None:
    config = parse_config(__doc__)

    projection_data_dir = config.run_dir / "projection" / "data"
    parquet_files = sorted(projection_data_dir.glob("*.parquet")) if projection_data_dir.exists() else []
    if not parquet_files:
        msg = f"Missing projection Parquet files under {projection_data_dir}. Run 3_project.py first."
        raise FileNotFoundError(msg)

    topk_dir = config.run_dir / "datablend" / "topk"

    # Read Step 3's projected records from Parquet, rank against the target query, and write JSONL.
    pipeline = Pipeline(
        name=f"{config.experiment_id}-4-datablend",
        description="Omni-Fuse step 4: Datablend ranking",
        stages=[
            ParquetReader(file_paths=str(projection_data_dir), files_per_partition=len(parquet_files)),
            DatablendRankingStage(config),
            JsonlWriter(path=str(topk_dir), mode="overwrite"),
        ],
    )
    tasks = pipeline.run(executor=RayDataExecutor())
    if not tasks:
        msg = f"Curator pipeline {pipeline.name} produced no output tasks"
        raise RuntimeError(msg)

    final_task = tasks[-1]
    result = {
        "run_dir": str(config.run_dir),
        "datablend_ranked_path": final_task._metadata.get("datablend_ranked_path"),
        "datablend_size": final_task._metadata.get("datablend_size"),
        "datablend_topk_dir": str(topk_dir),
        "datablend_topk_files": list(final_task.data),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
