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

"""Benchmark the Granary Indic ASR stage YAML on a metadata stage output, with the English ASR benchmark's checks."""

from pathlib import Path

from audio_qwen_omni_asr_benchmark import main

_PIPELINE_CONFIG = Path(__file__).resolve().parents[2] / "tutorials/audio/granary_v3_indic/asr_pipeline/pipeline.yaml"

if __name__ == "__main__":
    raise SystemExit(main(_PIPELINE_CONFIG))
