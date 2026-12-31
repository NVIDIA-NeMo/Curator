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

"""Step 1: Run Symmetric Nucleus Subsampling (SNS) over paired multimodal records."""

from __future__ import annotations

import json

from omnifuse_tutorial.stages import PairManifestReaderStage, SNSStage
from utils import parse_config

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.writer import JsonlWriter


def main() -> None:
    config = parse_config(__doc__)
    sns_records_dir = config.run_dir / "sns" / "records"

    # Read paired records from the configured data pools, refine each pair with SNS, and write JSONL.
    pipeline = Pipeline(
        name=f"{config.experiment_id}-1-sns",
        description="Omni-Fuse step 1: Symmetric Nucleus Subsampling",
        stages=[
            PairManifestReaderStage(config),
            SNSStage(config),
            JsonlWriter(path=str(sns_records_dir), mode="overwrite"),
        ],
    )
    tasks = pipeline.run(executor=RayDataExecutor())
    if not tasks:
        msg = f"Curator pipeline {pipeline.name} produced no output tasks"
        raise RuntimeError(msg)

    final_task = tasks[-1]
    result = {
        "run_dir": str(config.run_dir),
        "sns_manifest_path": final_task._metadata.get("sns_manifest_path"),
        "sns_records_dir": str(sns_records_dir),
        "sns_records_files": list(final_task.data),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
