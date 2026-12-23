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

"""Stage open Hugging Face speech data as the input of a Granary full pipeline benchmark.

Each ``--source`` is one language's parquet files on the Hugging Face Hub, for example
``hf://datasets/google/fleurs@<revision>/hi_in/train/*.parquet``, or its ``.tar.gz`` archives of audio files, for
example ``hf://datasets/espnet/yodas2.1@<revision>/data/ms000/audio/*.tar.gz``. Every source supplies an equal share of
``--target-audio-hours``, longest recordings first. The manifest rows are ``audio_item_id``, ``audio_filepath`` and
``duration``; the recording transcript is not written, because every VAD clip would inherit it as if it were a clip
label.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import fsspec
import soundfile as sf
from datasets import Audio, load_dataset
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_CACHE_DIR = "/tmp/curator/granary_data_cache"  # noqa: S108


def longest_rows(durations: list[float], seconds: float) -> list[int]:
    """Indices of the longest rows whose durations together reach ``seconds``, in row order."""
    chosen, taken = [], 0.0
    for index in sorted(range(len(durations)), key=lambda i: (-durations[i], i)):
        if taken >= seconds:
            break
        chosen.append(index)
        taken += durations[index]
    return sorted(chosen)


def unpack_archives(source: str, directory: Path) -> list[Path]:
    """Unpack every ``.tar.gz`` archive the source matches into ``directory`` and list the files in it."""
    fs, pattern = fsspec.core.url_to_fs(source)
    for archive in sorted(fs.glob(pattern)):  # glob, not open_files: that expands only patterns with "*"
        with fs.open(archive) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
            tar.extractall(directory / Path(archive).name, filter="data")
    return sorted(path for path in directory.rglob("*") if path.is_file())


def read_source(
    source: str, unpacked: Path, cache_dir: str
) -> tuple[list[tuple[float, str]], Callable[[int, Path], object]]:
    """Each recording's duration and format, and a function that writes recording ``index`` to a path."""
    if source.endswith(".tar.gz"):
        files = unpack_archives(source, unpacked)
        infos = [(i.duration, i.format.lower()) for i in map(sf.info, files)]
        return infos, lambda index, path: shutil.move(files[index], path)
    rows = load_dataset("parquet", data_files=source, split="train", cache_dir=cache_dir)
    rows = rows.select_columns(["audio"]).cast_column("audio", Audio(decode=False))
    # Keep only the fields: an info object holds on to its BytesIO, i.e. the whole recording.
    infos = [(i.duration, i.format.lower()) for i in (sf.info(io.BytesIO(r["audio"]["bytes"])) for r in rows)]
    return infos, lambda index, path: path.write_bytes(rows[index]["audio"]["bytes"])


def stage_dataset(
    output_path: Path, target_audio_hours: float, sources: list[str], cache_dir: str = DEFAULT_CACHE_DIR
) -> None:
    output_path = output_path.resolve()
    manifest_path = output_path / "manifest.jsonl"
    sources_path = output_path / "sources.json"
    if manifest_path.is_file():
        staged_sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.is_file() else []
        if sorted(staged_sources) != sorted(sources):
            msg = f"{output_path} was staged from {staged_sources}, not these --source paths; use a new --output-path"
            raise RuntimeError(msg)
        staged_s = sum(json.loads(line)["duration"] for line in manifest_path.open(encoding="utf-8"))
        if staged_s < target_audio_hours * 3600:
            msg = (
                f"{manifest_path} holds {staged_s / 3600:.2f} of the {target_audio_hours:.2f} hours requested; "
                "use a new --output-path"
            )
            raise RuntimeError(msg)
        logger.info(f"Reusing staged manifest at {manifest_path}")
        return
    # The source's path inside its repository, e.g. "hi_in/train/*.parquet" -> "hi_in_train".
    labels = [re.sub(r"[^\w.]+", "_", s.split("@", 1)[-1].split("/", 1)[-1].split("*")[0]).strip("_") for s in sources]
    if "" in labels or len(set(labels)) < len(labels):
        msg = f"--source paths must differ inside their repositories, so their files get distinct names: {labels}"
        raise ValueError(msg)
    share_s = target_audio_hours * 3600 / len(sources)
    audio_dir = output_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".jsonl.tmp")
    clips, seconds = 0, 0.0
    try:
        # Archives are unpacked next to the output and removed once their chosen files are moved out.
        with (
            temporary_manifest.open("w", encoding="utf-8") as manifest_file,
            tempfile.TemporaryDirectory(dir=output_path) as unpacked,
        ):
            for source, label in zip(sources, labels, strict=True):
                infos, write = read_source(source, Path(unpacked) / label, cache_dir)
                durations = [duration for duration, _ in infos]
                if sum(durations) < share_s:
                    msg = f"{source} holds {sum(durations) / 3600:.2f} of the {share_s / 3600:.2f} hours needed"
                    raise RuntimeError(msg)  # noqa: TRY301
                for index in longest_rows(durations, share_s):
                    item_id = f"{label}-{index:07d}"
                    audio_path = audio_dir / f"{item_id}.{infos[index][1]}"
                    write(index, audio_path)
                    record = {
                        "audio_item_id": item_id,
                        "audio_filepath": str(audio_path),
                        "duration": durations[index],
                    }
                    manifest_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    clips += 1
                    seconds += durations[index]
        sources_path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
        temporary_manifest.replace(manifest_path)
    except Exception:
        temporary_manifest.unlink(missing_ok=True)
        raise
    logger.success(
        f"Staged {clips} recordings / {seconds / 3600:.3f} hours from {len(sources)} sources at {manifest_path}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--target-audio-hours", type=float, required=True)
    parser.add_argument(
        "--source",
        dest="sources",
        action="append",
        required=True,
        help="one language's parquet or .tar.gz files, hf://datasets/<repo>@<revision>/<glob>; repeat per language",
    )
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    stage_dataset(**vars(parser.parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
