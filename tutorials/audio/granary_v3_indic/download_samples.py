# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Download one ASR group's sample recordings from the FLEURS test split and write its manifest.

Standard library only, so it runs on the host. Each clip is a pinned original (16 kHz mono WAV) read from the first
2 MiB of its language's archive; the full archives are never downloaded.
"""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # pragma: allowlist secret
BASE_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data"
ARCHIVE_PREFIX_BYTES = 2 * 1024 * 1024
# ASR group -> (FLEURS config, test-split file id, SHA-256 of the original WAV).
SAMPLES = {
    "indic": [
        (
            "hi_in",
            "10011266027513218401",
            "217f3abbd8e9cd3767d6e8b87d49fbf82421fc920a103de026b4586d7e644dc5",  # pragma: allowlist secret
        ),
        (
            "ta_in",
            "10015420708072669120",
            "449d0c9516dc1cf0d5082f0ffdb744b858dd0bb67033e2c02a13ea989987b439",  # pragma: allowlist secret
        ),
        (
            "bn_in",
            "10025278611427771211",
            "8c40e7d6c18122601972c4a8e11ba027f751ef9bad683f63a73501839cc62b66",  # pragma: allowlist secret
        ),
    ],
}


def _download_clips(config: str, wanted: dict[str, str]) -> dict[str, bytes]:
    """Read the wanted test-split members (file id -> SHA-256) from the first 2 MiB of the config's archive."""
    request = Request(  # noqa: S310
        f"{BASE_URL}/{config}/audio/test.tar.gz", headers={"Range": f"bytes=0-{ARCHIVE_PREFIX_BYTES - 1}"}
    )
    with urlopen(request, timeout=60) as response:  # noqa: S310
        prefix = response.read(ARCHIVE_PREFIX_BYTES)
    clips = {}
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        for member in archive:
            file_id = member.name.removeprefix("test/").removesuffix(".wav")
            if member.name != f"test/{file_id}.wav" or file_id not in wanted or not member.isfile():
                continue
            payload = archive.extractfile(member).read()
            if hashlib.sha256(payload).hexdigest() != wanted[file_id]:
                msg = f"FLEURS {config} test clip {file_id} does not match its pinned SHA-256"
                raise ValueError(msg)
            clips[file_id] = payload
            if len(clips) == len(wanted):
                break
    if clips.keys() != wanted.keys():
        msg = f"The first {ARCHIVE_PREFIX_BYTES} bytes of FLEURS {config} did not hold {sorted(wanted.keys() - clips.keys())}"
        raise ValueError(msg)
    return clips


def download_samples(pipeline: str, output_dir: Path) -> Path:
    """Save the ASR group's clips as <config>_<id>.wav and a manifest with absolute paths; return the manifest."""
    by_config: dict[str, dict[str, str]] = {}
    for config, file_id, sha256 in SAMPLES[pipeline]:
        by_config.setdefault(config, {})[file_id] = sha256
    output_dir = output_dir.expanduser().resolve()
    files: dict[Path, bytes] = {}
    rows = []
    for config, wanted in by_config.items():
        for file_id, payload in _download_clips(config, wanted).items():
            path = output_dir / f"{config}_{file_id}.wav"
            files[path] = payload
            rows.append({"audio_item_id": path.stem, "audio_filepath": str(path)})
    manifest = output_dir / "manifest.jsonl"
    files[manifest] = "".join(json.dumps(row) + "\n" for row in rows).encode()
    for path, payload in files.items():
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != payload)):
            msg = f"Refusing to overwrite a different existing file: {path}"
            raise FileExistsError(msg)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in files.items():
        if not path.exists():
            path.write_bytes(payload)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True, choices=sorted(SAMPLES), help="ASR group")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = download_samples(args.pipeline, args.output_dir)
    print(f"{len(SAMPLES[args.pipeline])} FLEURS test clips (CC-BY-4.0) and {manifest}")


if __name__ == "__main__":
    main()
