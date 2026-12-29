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

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking" / "scripts"))

from audio_granary_metadata_benchmark import _capped_manifest, _compose


def test_the_input_cap_draws_the_same_rows_in_whatever_order_they_come(tmp_path: Path) -> None:
    rows = [{"audio_item_id": f"clip{i}", "duration": 3600.0} for i in range(10)]
    manifest = tmp_path / "metadata.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _capped_manifest(manifest, None, tmp_path / "uncapped") == manifest
    capped = _capped_manifest(manifest, 3, tmp_path / "first")
    assert capped == tmp_path / "first" / "input" / "metadata.jsonl"
    assert len(capped.read_text().splitlines()) == 3
    manifest.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    assert _capped_manifest(manifest, 3, tmp_path / "second").read_text() == capped.read_text()


def test_paths_are_set_as_written_whatever_characters_they_hold(tmp_path: Path) -> None:
    odd = tmp_path / "run=1,[a] 'b' #c"
    yaml_config = Path(__file__).resolve().parents[3] / "tutorials/audio/granary_v2/metadata/pipeline.yaml"
    cfg = _compose(yaml_config, "xenna", manifest_path=odd / "in.jsonl", output_dir=odd, model_dir=odd)
    assert (cfg.manifest_path, cfg.output_dir, cfg.model_dir) == (str(odd / "in.jsonl"), str(odd), str(odd))
    assert cfg.backend == "xenna"
    assert _compose(yaml_config, None).backend == "ray_data"
