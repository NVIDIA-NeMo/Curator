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
from typing import TYPE_CHECKING

import hydra
from fsspec.core import url_to_fs
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from nemo_curator.config.run import create_executor_from_yaml, create_pipeline_from_yaml, create_ray_client_from_yaml
from nemo_curator.stages.audio.audio_agent import _verb_outputs
from nemo_curator.stages.audio.segmentation import nonspeech
from nemo_curator.tasks import EmptyTask

if TYPE_CHECKING:
    from nemo_curator.stages.audio.common.manifest_reader import ManifestReader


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


def _has_work(reader: ManifestReader, requested_key: str | None) -> bool:
    paths = [reader.manifest_path] if isinstance(reader.manifest_path, str) else reader.manifest_path
    for manifest in paths:
        fs, path = url_to_fs(manifest, **(reader.storage_options or {}))
        if not all(fs.exists(match) for match in fs.expand_path(path)):
            raise FileNotFoundError(manifest)
    partitioner, _ = reader.decompose()
    for group in partitioner.process(EmptyTask()):
        for manifest in group.data:
            fs, path = url_to_fs(manifest, **(reader.storage_options or {}))
            with fs.open(path, encoding="utf-8", mode="rt") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if requested_key is None:
                        return True
                    intervals = row[requested_key]
                    if not isinstance(intervals, list):
                        msg = f"Expected a list of native intervals in {requested_key!r}"
                        raise TypeError(msg)
                    if intervals:
                        return True
    return False


def run(cfg: DictConfig) -> None:
    bind_policy(cfg)
    pipeline = create_pipeline_from_yaml(cfg)
    reader, writer = pipeline.stages[0], pipeline.stages[-1]
    has_work = _has_work(reader, cfg.requested_intervals_key)
    outputs = _verb_outputs._prepare_staged_file_outputs([writer])
    try:
        fs, path = url_to_fs(writer.output_path)
        if fs.isdir(outputs[0].final_path):
            raise IsADirectoryError(outputs[0].final_path)
        parent = fs._parent(path)
        if parent:
            fs.makedirs(parent, exist_ok=True)
        # Exercise write and close on the actual filesystem before starting Ray.
        with fs.open(path, "wb") as probe:
            probe.write(b"probe")
        fs.rm(path)
        writer.prepare_on_driver()
        try:
            if has_work:
                executor = create_executor_from_yaml(cfg)
                client = create_ray_client_from_yaml(cfg)
                try:
                    client.start()
                    pipeline.run(executor=executor)
                finally:
                    client.stop()
            else:
                logger.info("No requested audio to verify; publishing empty evidence")
            writer.finalize()
        finally:
            writer.abort_on_driver()
        _verb_outputs._promote_staged_file_outputs(outputs)
    finally:
        _verb_outputs._discard_staged_file_outputs(outputs)
        _verb_outputs._restore_staged_file_outputs(outputs)


@hydra.main(version_base=None, config_path=".", config_name="pipeline")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
