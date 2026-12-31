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

"""Step 2: Run the Expert Embedding Engine (EEE) on SNS-refined records."""

from __future__ import annotations

import json

from omnifuse_tutorial.stages import EEEEmbeddingStage
from utils import parse_config

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer import ParquetWriter


def main() -> None:
    config = parse_config(__doc__)

    sns_records_dir = config.run_dir / "sns" / "records"
    jsonl_files = sorted(sns_records_dir.glob("*.jsonl")) if sns_records_dir.exists() else []
    if not jsonl_files:
        msg = f"Missing SNS JSONL files under {sns_records_dir}. Run 1_sns.py first."
        raise FileNotFoundError(msg)

    embeddings_data_dir = config.run_dir / "embeddings" / "data"

    # Read Step 1's SNS-refined records, compute per-expert embeddings, and write Parquet.
    pipeline = Pipeline(
        name=f"{config.experiment_id}-2-embed",
        description="Omni-Fuse step 2: Expert Embedding Engine",
        stages=[
            JsonlReader(file_paths=str(sns_records_dir), files_per_partition=len(jsonl_files)),
            EEEEmbeddingStage(config),
            ParquetWriter(path=str(embeddings_data_dir), mode="overwrite"),
        ],
    )
    tasks = pipeline.run(executor=RayDataExecutor())
    if not tasks:
        msg = f"Curator pipeline {pipeline.name} produced no output tasks"
        raise RuntimeError(msg)

    final_task = tasks[-1]
    result = {
        "run_dir": str(config.run_dir),
        "embedding_metadata_path": final_task._metadata.get("embedding_metadata_path"),
        "embeddings_parquet_dir": str(embeddings_data_dir),
        "embeddings_parquet_files": list(final_task.data),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
