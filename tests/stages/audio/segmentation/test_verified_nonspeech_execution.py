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

import errno
from pathlib import Path
from typing import IO
from unittest.mock import Mock

import pytest
from fsspec.core import url_to_fs
from omegaconf import OmegaConf

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.audio.common import ManifestReader, ManifestWriterStage
from tutorials.audio.verified_nonspeech import run


@pytest.fixture
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text('{"requests":[[0,1]]}\n')
    output = tmp_path / "evidence.jsonl"
    client = Mock()
    executor = Mock()
    monkeypatch.setattr(run, "bind_policy", lambda _: None)
    monkeypatch.setattr(run, "create_ray_client_from_yaml", lambda _: client)
    monkeypatch.setattr(run, "create_executor_from_yaml", lambda _: executor)
    cfg = OmegaConf.create({"requested_intervals_key": "requests", "output_path": str(output)})
    monkeypatch.setattr(
        run,
        "create_pipeline_from_yaml",
        lambda cfg: Pipeline(
            "test",
            stages=[
                ManifestReader(str(manifest), files_per_partition=1),
                ManifestWriterStage(cfg.output_path),
            ],
        ),
    )
    return cfg, manifest, output, client, executor


@pytest.mark.parametrize("contents", ["", " \n", '{"requests":[]}\n'])
def test_empty_input_skips_ray(driver: tuple, contents: str) -> None:
    cfg, manifest, output, client, executor = driver
    manifest.write_text(contents)
    run.run(cfg)
    client.start.assert_not_called()
    executor.execute.assert_not_called()
    assert output.read_bytes() == b""


def test_output_probe_precedes_ray(driver: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, _, output, client, _ = driver
    fs, _ = url_to_fs(str(output))
    original = fs.open

    def reject_write(path: str, mode: str, **kwargs) -> IO:
        if mode == "wb":
            raise PermissionError(path)
        return original(path, mode, **kwargs)

    monkeypatch.setattr(fs, "open", reject_write)
    with pytest.raises(PermissionError):
        run.run(cfg)
    client.start.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("reason", ["quota", "disk", "worker"])
def test_failed_run_releases_client_and_retries_cleanly(
    driver: tuple, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _, output, client, executor = driver
    output.write_bytes(b"previous successful run\n")

    def fail(stages: list, _tasks: object) -> None:
        writer = stages[-1]
        writer.setup()
        writer.write_jsonl_batch('{"valid":1}\n')
        if reason == "worker":
            msg = "inference worker failed"
            raise RuntimeError(msg)
        # Model a filesystem that first accepts a prefix, then fails during append.
        original_open = writer._fs.open

        def failing_append(path: str, mode: str, **kwargs) -> IO:
            stream = original_open(path, mode, **kwargs)
            if path == writer.output_path and mode == "a":
                write = stream.write

                def partial_write(records: str) -> None:
                    write(records[:4])
                    raise OSError(errno.EDQUOT if reason == "quota" else errno.ENOSPC, reason)

                stream.write = partial_write
            return stream

        with monkeypatch.context() as patch:
            patch.setattr(writer._fs, "open", failing_append)
            writer.write_jsonl_batch('{"partial":1}\n')

    executor.execute.side_effect = fail
    with pytest.raises((RuntimeError, OSError), match=reason):
        run.run(cfg)
    client.stop.assert_called_once()
    assert output.read_bytes() == b"previous successful run\n"
    assert list(output.parent.glob("*.tmp*")) == []

    def success(stages: list, _tasks: object) -> None:
        stages[-1].setup()
        stages[-1].write_jsonl_batch('{"retry":1}\n')

    executor.execute.side_effect = success
    run.run(cfg)
    assert output.read_text() == '{"retry":1}\n'


def test_empty_input_object_store(driver: tuple) -> None:
    cfg, source, _, client, _ = driver
    source.write_text("")
    cfg.output_path = "memory://nonspeech-test/empty.jsonl"
    fs, path = url_to_fs(cfg.output_path)
    try:
        run.run(cfg)
        assert fs.cat_file(path) == b""
        assert fs.ls("/nonspeech-test", detail=False) == [path]
        client.start.assert_not_called()
    finally:
        fs.rm("/nonspeech-test", recursive=True)
