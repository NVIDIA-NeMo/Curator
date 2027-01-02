# Copyright (c) 2027, NVIDIA CORPORATION.  All rights reserved.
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
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from nemo_curator.models.audio.lid import build_whisper_encoder_tensorrt_engine as builder


class _FakeWhisperModel:
    device = torch.device("cpu")
    dims = SimpleNamespace(n_mels=80)

    def eval(self) -> "_FakeWhisperModel":
        return self

    @staticmethod
    def encoder(mel: torch.Tensor) -> torch.Tensor:
        return mel[:, :4, :8]

    @staticmethod
    def detect_language(features: torch.Tensor) -> tuple[torch.Tensor, None]:
        return features[:, 0, 0], None


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stand-ins for Whisper, the ONNX exporter, TensorRT and the language-ID encoder."""
    model = _FakeWhisperModel()
    sdpa = {"enabled": True}

    @contextmanager
    def disable_sdpa() -> Iterator[None]:
        sdpa["enabled"] = False
        try:
            yield
        finally:
            sdpa["enabled"] = True

    whisper = SimpleNamespace(
        load_model=MagicMock(return_value=model),
        audio=SimpleNamespace(N_FRAMES=10),
        model=SimpleNamespace(disable_sdpa=disable_sdpa),
    )
    exports: list[dict[str, object]] = []

    def export(_module: object, example: tuple[torch.Tensor], path: str, **kwargs: object) -> None:
        exports.append(
            {
                "mel": tuple(example[0].shape),
                "sdpa": sdpa["enabled"],
                **{key: kwargs[key] for key in ("input_names", "output_names", "dynamic_axes")},
            }
        )
        Path(path).write_bytes(b"onnx")

    trt = MagicMock()
    trt.__version__ = "10.0.0"
    trt_builder = trt.Builder.return_value
    trt_builder.create_builder_config.return_value.add_optimization_profile.return_value = 0
    trt_builder.build_serialized_network.return_value = b"engine"

    def encode(mel: torch.Tensor) -> torch.Tensor:
        features = model.encoder(mel).clone()
        features[1] += 0.25
        return features

    engine = MagicMock(side_effect=encode)
    encoder_type = MagicMock(return_value=engine)
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(builder, "_import_whisper", lambda: whisper)
    monkeypatch.setattr(builder, "WhisperTensorRTEncoder", encoder_type)
    monkeypatch.setattr(builder.torch.onnx, "export", export)
    monkeypatch.setattr(builder.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(builder.torch.cuda, "get_device_name", lambda: "test GPU")
    return SimpleNamespace(
        whisper=whisper,
        exports=exports,
        trt_builder=trt_builder,
        fp16_flag=trt.BuilderFlag.FP16,
        engine=engine,
        encoder_type=encoder_type,
    )


def test_main_publishes_the_verified_engine_with_its_mel_profile(tmp_path: Path, fakes: SimpleNamespace) -> None:
    output = tmp_path / "models" / "whisper.plan"
    profile = ["--min-batch", "1", "--opt-batch", "2", "--max-batch", "4"]

    builder.main(["--checkpoint", "medium", "--output", str(output), *profile, "--fp16"])

    fakes.whisper.load_model.assert_called_once_with("medium", device="cuda")
    assert fakes.exports == [
        {
            "mel": (2, 80, 10),
            "sdpa": False,
            "input_names": ["mel"],
            "output_names": ["audio_features"],
            "dynamic_axes": {"mel": {0: "batch"}, "audio_features": {0: "batch"}},
        }
    ]
    config = fakes.trt_builder.create_builder_config.return_value
    fakes.trt_builder.create_optimization_profile.return_value.set_shape.assert_called_once_with(
        "mel", (1, 80, 10), (2, 80, 10), (4, 80, 10)
    )
    config.set_flag.assert_called_once_with(fakes.fp16_flag)
    fakes.encoder_type.assert_called_once()
    fakes.engine.close.assert_called_once_with()

    assert output.read_bytes() == b"engine"
    assert sorted(path.name for path in output.parent.iterdir()) == ["whisper.plan", "whisper.plan.json"]
    metadata = json.loads(output.with_suffix(".plan.json").read_text())
    assert metadata["precision"] == "fp16"
    assert metadata["profiles"] == {"mel": {"min": [1, 80, 10], "opt": [2, 80, 10], "max": [4, 80, 10]}}
    assert metadata["verification"] == {"feature_max_abs_diff": pytest.approx(0.25), "language_agreement": 0.5}


def test_engine_rejected_by_the_language_id_encoder_is_not_published(tmp_path: Path, fakes: SimpleNamespace) -> None:
    fakes.encoder_type.side_effect = ValueError("Whisper encoder engine is missing tensor 'mel'")

    with pytest.raises(ValueError, match="missing tensor"):
        builder.main(["--checkpoint", "medium", "--output", str(tmp_path / "whisper.plan")])

    assert list(tmp_path.iterdir()) == []


def test_main_keeps_an_existing_engine(tmp_path: Path, fakes: SimpleNamespace) -> None:
    output = tmp_path / "whisper.plan"
    output.write_bytes(b"previous")

    with pytest.raises(FileExistsError, match="already exists"):
        builder.main(["--checkpoint", "medium", "--output", str(output)])

    assert output.read_bytes() == b"previous"
    fakes.whisper.load_model.assert_not_called()


@pytest.mark.parametrize(
    "invalid_args",
    [
        ["--min-batch", "0"],
        ["--min-batch", "8", "--opt-batch", "4"],
        ["--opt-batch", "33"],
        ["--workspace-gb", "0"],
    ],
)
def test_parse_args_rejects_invalid_build_limits(tmp_path: Path, invalid_args: list[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        builder._parse_args(["--checkpoint", "medium", "--output", str(tmp_path / "whisper.plan"), *invalid_args])
