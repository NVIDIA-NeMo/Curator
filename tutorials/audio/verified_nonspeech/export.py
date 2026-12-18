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

"""Reduce verified ASR windows globally into a duration-balanced, reference-only CutSet."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import re
import sqlite3
import struct
import tempfile
from pathlib import Path

from nemo_curator.stages.audio.io.webdataset_reference import AudioMemberReference
from nemo_curator.stages.audio.segmentation.nonspeech import SOURCE_CONTEXT_PASS, crop_windows

PROMPT = "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers."


def _encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _window_verdict(row: dict) -> str:
    texts = [row.get(k) for k in ("asr_first", "asr_second")]
    activity = [row.get(k) for k in ("crop_vad", "crop_diar")]
    if (
        any(row.get(k) for k in ("first_skip", "second_skip"))
        or any(not isinstance(t, str) for t in texts)
        or any(not isinstance(d, list) or len(d) != 1 or not isinstance(d[0], list) for d in activity)
    ):
        return "failed"
    if any(d[0] for d in activity) or any(c.isalnum() for t in texts for c in t):
        return "speech"
    return "quiet"


def _ingest(db: sqlite3.Connection, inputs: list[Path]) -> tuple[str, int]:
    db.execute(
        "CREATE TABLE evidence(source, a INTEGER, b INTEGER, ref, pass INTEGER, l INTEGER, r INTEGER, ch INTEGER, verdict, PRIMARY KEY(source,a,b,ref,pass,l,r,ch)) WITHOUT ROWID"
    )
    policies = set()
    physical_rows = 0
    for path in inputs:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                physical_rows += 1
                ref = AudioMemberReference(**row["audio_member"])
                win = row["verification_window"]
                policy = win.get("policy")
                if (
                    not isinstance(policy, str)
                    or len(policy) != hashlib.sha256().digest_size * 2
                    or any(c not in "0123456789abcdef" for c in policy)
                ):
                    msg = "Missing verification policy identity"
                    raise ValueError(msg)
                policies.add(policy)
                if len(policies) != 1:
                    msg = "Cannot merge evidence from different verification policies"
                    raise ValueError(msg)
                source = win["source"]
                if (
                    not isinstance(source, str)
                    or len(source) != hashlib.sha256().digest_size * 2
                    or any(c not in "0123456789abcdef" for c in source)
                ):
                    msg = "Missing native source identity"
                    raise ValueError(msg)
                left, right, ch = (win[k] for k in ("left", "right", "channel"))
                verdict = _window_verdict(row)
                # Retries may repeat a window; any adverse result permanently vetoes the crop.
                memberships = win["crops"]
                if not isinstance(memberships, list) or not memberships:
                    msg = "Missing crop memberships for verification window"
                    raise ValueError(msg)
                for a, b, view in memberships:
                    if not all(type(x) is int for x in (a, b, view, left, right, ch)) or not (
                        0 <= a < b <= ref.num_frames
                        and 0 <= left < right <= ref.num_frames
                        and left < b
                        and a < right
                        and (view == SOURCE_CONTEXT_PASS or a <= left < right <= b)
                        and 0 <= ch < ref.channels
                        and view in (0, 1, 2)
                    ):
                        msg = "Invalid verification window coordinates"
                        raise ValueError(msg)
                    db.execute(
                        "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET verdict=CASE WHEN 'failed' IN (evidence.verdict, excluded.verdict) THEN 'failed' WHEN 'speech' IN (evidence.verdict,excluded.verdict) THEN 'speech' ELSE 'quiet' END",
                        (source, a, b, _encode(row["audio_member"]), view, left, right, ch, verdict),
                    )
    if not policies:
        msg = "No verification evidence"
        raise ValueError(msg)
    return policies.pop(), physical_rows


def _select_candidates(  # noqa: PLR0913
    db: sqlite3.Connection, *, minimum: float, maximum: float, bins: int, window: float, stride: float, seed: int
) -> tuple[list[int], dict]:
    db.execute(
        "CREATE TABLE candidates(bin INTEGER, priority TEXT, source TEXT, a INTEGER, b INTEGER, ref TEXT, PRIMARY KEY(bin,priority,source,a,b)) WITHOUT ROWID"
    )
    counts = [0] * bins
    reasons = {"incomplete": 0, "failed": 0, "speech": 0, "overlap": 0, "outside_duration": 0, "cross_context": 0}
    cursor_source = None
    cursor = 0
    query = "SELECT source,a,b,ref,pass,l,r,ch,verdict FROM evidence ORDER BY source,a,b,ref,pass,l,r,ch"
    db.execute("CREATE INDEX adverse_windows ON evidence(source,l,r) WHERE verdict != 'quiet'")
    for (source, a, b, ref_json), rows in itertools.groupby(db.execute(query), key=lambda r: r[:4]):
        ref = AudioMemberReference(**json.loads(ref_json))
        expected = (
            (view, left, right, ch)
            for view, left, right in crop_windows(
                a, b, ref.sample_rate, window, stride, recording_frames=ref.num_frames
            )
            for ch in range(ref.channels)
        )
        reason = None
        for observed, coord in itertools.zip_longest(rows, expected):
            if observed is None or observed[4:8] != coord:
                reason = "incomplete"
                break
            if observed[8] != "quiet":
                reason = observed[8]
                break
        if reason:
            reasons[reason] += 1
            continue
        if db.execute(
            "SELECT 1 FROM evidence WHERE source=? AND verdict!='quiet' AND l<? AND r>? LIMIT 1", (source, b, a)
        ).fetchone():
            reasons["cross_context"] += 1
            continue
        duration = (b - a) / ref.sample_rate
        if not minimum <= duration <= maximum:
            reasons["outside_duration"] += 1
            continue
        if source != cursor_source:
            cursor_source, cursor = source, 0
        if a < cursor:
            reasons["overlap"] += 1
            continue
        cursor = b
        index = min(bins - 1, int(bins * math.log(duration / minimum) / math.log(maximum / minimum)))
        rank = hashlib.sha256(f"{seed}:{source}:{a}:{b}".encode()).hexdigest()
        db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?)", (index, rank, source, a, b, ref_json))
        counts[index] += 1
    return counts, reasons


def _cut(source: str, a: int, b: int, ref: AudioMemberReference, prompt: str) -> dict:
    rid = f"nonspeech-{source}"
    cid = f"{rid}-{a}-{b}"
    channels = list(range(ref.channels))
    duration = (b - a) / ref.sample_rate
    return {
        "id": cid,
        "type": "MonoCut",
        "start": a / ref.sample_rate,
        "duration": duration,
        "channel": 0,
        "recording": {
            "id": rid,
            "sampling_rate": ref.sample_rate,
            "num_samples": ref.num_frames,
            "duration": ref.num_frames / ref.sample_rate,
            "channel_ids": channels,
            "sources": [{"type": "shar_ptr", "channels": channels, "source": ref.shar_pointer()}],
        },
        "supervisions": [
            {"id": cid, "recording_id": rid, "start": 0.0, "duration": duration, "channel": 0, "text": ""}
        ],
        "custom": {"context": prompt, "native_start_frame": a, "native_end_frame": b, "native_pcm_sha256": source},
    }


def export(  # noqa: PLR0913
    inputs: list[Path],
    output: Path,
    *,
    minimum: float = 0.5,
    maximum: float = 3600,
    bins: int = 64,
    target_hours: float | None = None,
    window: float = 30,
    stride: float = 25,
    seed: int = 0,
    prompt: str = PROMPT,
) -> dict:
    """Pick equal counts per log bin, stopping after the first round meeting the hours target."""
    if any(re.search(r"\.audio-agent-[0-9a-f]{32}-\d+\.tmp(?:\.|$)", path.name) for path in inputs):
        msg = "Evidence has not been published; supply the final manifest paths"
        raise ValueError(msg)
    if not inputs or not (0 < minimum < maximum < math.inf and bins > 0 and 0 < stride <= window < math.inf):
        msg = "Invalid input, duration bins, or verification geometry"
        raise ValueError(msg)
    if target_hours is not None and not 0 < target_hours < math.inf:
        msg = "target_hours must be positive and finite"
        raise ValueError(msg)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nonspeech-", dir=output.parent) as tmp:
        work = Path(tmp)

        with contextlib.closing(sqlite3.connect(work / "evidence.sqlite")) as db:
            policy, physical_rows = _ingest(db, inputs)
            eligible, reasons = _select_candidates(
                db, minimum=minimum, maximum=maximum, bins=bins, window=window, stride=stride, seed=seed
            )
            cursors = [
                db.execute("SELECT source,a,b,ref FROM candidates WHERE bin=? ORDER BY priority,source,a,b", (i,))
                for i in range(bins)
            ]
            dest = work / "release"
            dest.mkdir()
            seconds = [0.0] * bins
            rounds = 0
            digest = hashlib.sha256()
            with (dest / "cuts.jsonl").open("wb") as manifest, (dest / "cuts.jsonl.idx").open("wb") as sidecar:
                for rows in zip(*cursors, strict=False):
                    for i, (source, a, b, ref_json) in enumerate(rows):
                        cut = _cut(source, a, b, AudioMemberReference(**json.loads(ref_json)), prompt)
                        sidecar.write(struct.pack("<Q", manifest.tell()))
                        data = (_encode(cut) + "\n").encode()
                        manifest.write(data)
                        digest.update(data)
                        seconds[i] += cut["duration"]
                    rounds += 1
                    if target_hours is not None and sum(seconds) >= target_hours * 3600:
                        break
                sidecar.write(struct.pack("<Q", manifest.tell()))
            report = {
                "physical_window_rows_read": physical_rows,
                "distinct_crop_window_memberships": db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0],
                "cuts": bins * rounds,
                "hours": sum(seconds) / 3600,
                "count_per_bin": rounds,
                "bin_eligible_counts": eligible,
                "bin_selected_hours": [s / 3600 for s in seconds],
                "exclusions": reasons,
                "manifest_sha256": digest.hexdigest(),
                "target_hours": target_hours,
                "policy_sha256": policy,
                "duration_range_seconds": [minimum, maximum],
                "bins": bins,
                "seed": seed,
            }
            if not rounds or (target_hours is not None and report["hours"] < target_hours):
                msg = f"Insufficient balanced coverage: {report['hours']:.6f} h; eligible counts by bin: {eligible}"
                raise ValueError(msg)
            (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            dest.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-seconds", type=float, default=0.5, dest="minimum")
    parser.add_argument("--max-seconds", type=float, default=3600, dest="maximum")
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--target-hours", type=float)
    parser.add_argument("--window", type=float, default=30)
    parser.add_argument("--stride", type=float, default=25)
    parser.add_argument("--seed", type=int, default=0)
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
