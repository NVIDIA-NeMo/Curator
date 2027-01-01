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

"""Export Whisper's audio encoder and build the TensorRT engine used for language identification.

Language identification encodes one fixed 30-second Mel window and runs a single decoder step, so
the encoder holds nearly all of the compute. Only the batch dimension of the engine is dynamic.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from nemo_curator.models.audio.lid.whisper import WhisperTensorRTEncoder, _import_whisper
from nemo_curator.utils.atomic_io import write_json_atomically

if TYPE_CHECKING:
    from collections.abc import Sequence

_INPUT = WhisperTensorRTEncoder._INPUT
_OUTPUT = WhisperTensorRTEncoder._OUTPUT


@torch.inference_mode()
def _export_onnx(model: torch.nn.Module, onnx_path: Path, mel_shape: tuple[int, int]) -> None:
    mel = torch.randn((2, *mel_shape), device=model.device)
    # Whisper's own switch to its explicit attention math keeps the fused
    # scaled_dot_product_attention call out of the traced graph.
    with _import_whisper().model.disable_sdpa():
        torch.onnx.export(
            model.encoder,
            (mel,),
            str(onnx_path),
            input_names=[_INPUT],
            output_names=[_OUTPUT],
            dynamic_axes={_INPUT: {0: "batch"}, _OUTPUT: {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )


def _build_engine(
    args: argparse.Namespace,
    onnx_path: Path,
    engine_path: Path,
    shapes: Sequence[tuple[int, int, int]],
) -> str:
    try:
        import tensorrt as trt
    except ImportError as error:
        msg = "TensorRT Python bindings are required to build the Whisper encoder engine"
        raise RuntimeError(msg) from error

    trt_logger = trt.Logger(trt.Logger.INFO if args.verbose else trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)
    # Parse from the file, not its bytes: encoders above 2 GB are exported with
    # external weight files that TensorRT resolves beside the ONNX path.
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        msg = f"Failed to parse {onnx_path}:\n{errors}"
        raise RuntimeError(msg)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb * (1 << 30))
    config.builder_optimization_level = 5
    if args.fp16:
        if not builder.platform_has_fast_fp16:
            msg = "This GPU does not provide fast FP16 TensorRT kernels"
            raise RuntimeError(msg)
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape(_INPUT, *shapes)
    if config.add_optimization_profile(profile) < 0:
        msg = f"TensorRT rejected the {_INPUT} profile: {list(shapes)}"
        raise RuntimeError(msg)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        msg = "TensorRT failed to build the Whisper encoder engine"
        raise RuntimeError(msg)
    engine_path.write_bytes(serialized_engine)
    return trt.__version__


@torch.inference_mode()
def _verify(model: torch.nn.Module, engine_path: Path, shape: tuple[int, int, int]) -> dict[str, float]:
    """Compare the engine with the PyTorch encoder on one seeded random Mel batch.

    Random Mels are not speech, so the detected languages mean nothing by themselves;
    their agreement shows whether both encoders drive the decoder to the same token.
    """
    generator = torch.Generator(device=model.device).manual_seed(0)
    mel = torch.randn(shape, generator=generator, device=model.device)
    expected = model.encoder(mel)
    # Loading through the language-ID encoder applies its tensor-name and profile checks.
    encoder = WhisperTensorRTEncoder(engine_path)
    try:
        actual = encoder(mel).to(expected.dtype)
        expected_tokens, _ = model.detect_language(expected)
        actual_tokens, _ = model.detect_language(actual)
        # shortcut: reports the differences without a pass/fail tolerance, add one
        # when the acceptable FP16 difference has been measured.
        return {
            "feature_max_abs_diff": float((expected - actual).abs().max()),
            "language_agreement": float((expected_tokens == actual_tokens).float().mean()),
        }
    finally:
        encoder.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Whisper model name or local .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination .plan file")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=16)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--workspace-gb", type=int, default=32)
    parser.add_argument("--fp16", action="store_true", help="Allow FP16 kernels; inputs and outputs stay FP32")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.min_batch <= args.opt_batch <= args.max_batch:
        parser.error("batch profile must satisfy 1 <= min-batch <= opt-batch <= max-batch")
    if args.workspace_gb < 1:
        parser.error("workspace-gb must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        msg = "CUDA is unavailable; build the TensorRT engine on its target GPU"
        raise RuntimeError(msg)
    if args.output.exists():
        msg = f"Whisper encoder engine already exists: {args.output}"
        raise FileExistsError(msg)

    whisper = _import_whisper()
    model = whisper.load_model(args.checkpoint, device="cuda").eval()
    mel_shape = (int(model.dims.n_mels), int(whisper.audio.N_FRAMES))
    shapes = [(batch, *mel_shape) for batch in (args.min_batch, args.opt_batch, args.max_batch)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # The ONNX graph and the unverified engine stay in a directory that is removed after the build.
    with tempfile.TemporaryDirectory(prefix=".whisper-encoder-", dir=args.output.parent) as temporary_dir:
        onnx_path = Path(temporary_dir) / "encoder.onnx"
        engine_path = Path(temporary_dir) / "encoder.plan"
        _export_onnx(model, onnx_path, mel_shape)
        tensorrt_version = _build_engine(args, onnx_path, engine_path, shapes)
        verification = _verify(model, engine_path, shapes[1])
        engine_path.replace(args.output)

    write_json_atomically(
        args.output.with_suffix(args.output.suffix + ".json"),
        {
            "model_type": "whisper_encoder",
            "checkpoint": args.checkpoint,
            "gpu": torch.cuda.get_device_name(),
            "precision": "fp16" if args.fp16 else "fp32",
            "profiles": {_INPUT: dict(zip(("min", "opt", "max"), shapes, strict=True))},
            "tensorrt_version": tensorrt_version,
            "verification": verification,
        },
        indent=2,
    )
    print(
        f"Built {args.output}; feature_max_abs_diff={verification['feature_max_abs_diff']:.3g}, "
        f"language_agreement={verification['language_agreement']:.3f}"
    )


if __name__ == "__main__":
    main()
