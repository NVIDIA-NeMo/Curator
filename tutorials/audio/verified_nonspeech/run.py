# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run a Granary-style Curator pipeline with a fingerprint of its resolved inference policy."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from importlib import metadata
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from nemo_curator.config.run import create_executor_from_yaml, create_pipeline_from_yaml, create_ray_client_from_yaml
from nemo_curator.stages.audio.segmentation import nonspeech


def _check_checkpoints(cfg: DictConfig) -> None:
    """The verified recipe requires immutable revisions and independent ASR models."""
    skip_keys = {"asr_first": "first_skip", "asr_second": "second_skip"}
    recognizers = {}
    for stage in cfg.stages:
        kwargs = stage.get("adapter_kwargs", {})
        model_id = stage.get("model_id") or kwargs.get("model_id")
        if model_id is None:
            adapter = stage.get("adapter_target")
            if adapter and adapter != "nemo_curator.models.audio.vad.silero.SileroVADAdapter":
                msg = f"Verification requires explicit checkpoint identity for {adapter!r}"
                raise ValueError(msg)
            continue
        if Path(model_id).exists() or not re.fullmatch(r"[0-9a-f]{40}", kwargs.get("revision") or ""):
            msg = f"Expected a Hub model with an immutable commit revision for {model_id!r}"
            raise ValueError(msg)
        key = stage.get("pred_text_key")
        if key in skip_keys:
            if (
                stage.get("skip_me_key") != skip_keys[key]
                or not stage.get("unsupported_language_marks_skip", True)
                or stage.get("skip_if_output_exists", False)
            ):
                msg = f"Verification ASR {key!r} must run inference and preserve its configured skip field"
                raise ValueError(msg)
            if key in recognizers:
                msg = f"Duplicate ASR evidence field {key!r}"
                raise ValueError(msg)
            recognizers[key] = model_id.casefold()
    if recognizers.keys() != skip_keys.keys() or len(set(recognizers.values())) != len(skip_keys):
        msg = "Expected two distinct ASR checkpoints for verification"
        raise ValueError(msg)


def bind_policy(cfg: DictConfig) -> str:
    """Bind only matching model settings, implementations and runtimes across input partitions."""
    _check_checkpoints(cfg)
    if cfg.requested_intervals_key is not None:
        cfg.stages[0].required_fields = ["audio_member", cfg.requested_intervals_key]
    policies = []
    files = {}
    windows = None
    for stage in cfg.stages[1:-1]:
        cls = hydra.utils.get_class(stage._target_)
        targets = [cls]
        if "adapter_target" in stage:
            targets.append(hydra.utils.get_class(stage.adapter_target))
        if cls.__name__ == "NonspeechWindowsStage":
            windows = stage
            stage.policy_id = "unbound"
        for target in targets:
            path = inspect.getsourcefile(target)
            if not path:
                msg = f"Cannot fingerprint {target}"
                raise ValueError(msg)
            files[target.__module__] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        policies.append(OmegaConf.to_container(stage, resolve=True, throw_on_missing=True))
    if windows is None:
        msg = "Missing nonspeech window stage"
        raise ValueError(msg)
    files[nonspeech.__name__] = hashlib.sha256(Path(nonspeech.__file__).read_bytes()).hexdigest()
    versions = {
        package: metadata.version(package)
        for package in ("numpy", "scipy", "silero-vad", "torch", "torchaudio", "transformers")
    }
    raw = json.dumps({"stages": policies, "files": files, "versions": versions}, sort_keys=True, separators=(",", ":"))
    windows.policy_id = hashlib.sha256(raw.encode()).hexdigest()
    return windows.policy_id


@hydra.main(version_base=None, config_path=".", config_name="pipeline")
def main(cfg: DictConfig) -> None:
    bind_policy(cfg)
    client = create_ray_client_from_yaml(cfg)
    client.start()
    try:
        create_pipeline_from_yaml(cfg).run(executor=create_executor_from_yaml(cfg))
    finally:
        client.stop()


if __name__ == "__main__":
    main()
