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
# asr_pipeline folder -> (FLEURS config, test-split file id, SHA-256 of the original WAV).
SAMPLES = {
    "en_qwen_omni_qwen_asr": [
        (
            "en_us",
            "1003119935936341070",
            "33aca50159ec2e3cbcc894eb26faa916d6badb1b49fb75994973561540a7f012",  # pragma: allowlist secret
        ),
        (
            "en_us",
            "10052240106321793346",
            "7603cae3294309ef70d234180cefccc3b13865ee525262228a636069b9b62841",  # pragma: allowlist secret
        ),
    ],
    "european_qwen_omni_qwen_asr": [
        (
            "it_it",
            "10000151032537989529",
            "65e5fc8ce454bf33767fb2aa2f85f7c1b4409ec55579c79824a325d33480d374",  # pragma: allowlist secret
        ),
        (
            "de_de",
            "10009182821551087671",
            "90d0470adf728783e98cc8dddd51e2c2cbf0d6bf360da65f7d2ac5c3e65876aa",  # pragma: allowlist secret
        ),
    ],
    "european_parakeet_v3_whisper": [
        (
            "pl_pl",
            "10003602174340488201",
            "c63af76a5badf2dbce622732e6ca8b92a38591a7e2e8cc4e6ce6035aae299702",  # pragma: allowlist secret
        ),
        (
            "cs_cz",
            "10008901044567586183",
            "8968abc80072b93069ac98995885a45457717bb80317fb06de5b04a7321eaaf7",  # pragma: allowlist secret
        ),
    ],
    "european_whisper_parakeet_v3": [
        (
            "lt_lt",
            "10003789304193650483",
            "b3a6810002520d245fbc9c7ef0ecbd4aa62b914d52a707c806deb05cb71224ff",  # pragma: allowlist secret
        ),
        (
            "uk_ua",
            "10021730821550109934",
            "3fd525aa0804a05dbe27298c3ac15455a3ac6d16d4cdee572dd54b9a26c36535",  # pragma: allowlist secret
        ),
    ],
    "th_fa_qwen_asr_whisper": [
        (
            "th_th",
            "10021525843523202225",
            "d3c1f7278bb82f716a5ef7b804959d3ad655cf4790be0fc432a12de962d8a2d8",  # pragma: allowlist secret
        ),
        (
            "fa_ir",
            "10051486205118679596",
            "41f59b02714adaedcf9f3dfb6fcb7ca6843df254c634762f718bba76f743c255",  # pragma: allowlist secret
        ),
    ],
    "ms_tl_whisper_qwen_asr": [
        (
            "ms_my",
            "10062125627022651783",
            "c607055df128bd915ee8b6f580836b2cb2653b5c3a21b1244dafc11b3187ae71",  # pragma: allowlist secret
        ),
        (
            "fil_ph",
            "10030073068120699612",
            "87b24e3717f94b157d76e136af5522ef05d9bb9322e90c7d81a73aeb8030fcd5",  # pragma: allowlist secret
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
    parser.add_argument("--pipeline", required=True, choices=sorted(SAMPLES), help="asr_pipeline folder name")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = download_samples(args.pipeline, args.output_dir)
    print(f"{len(SAMPLES[args.pipeline])} FLEURS test clips (CC-BY-4.0) and {manifest}")


if __name__ == "__main__":
    main()
