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

"""Speaker diarization on CallHome English using Streaming Sortformer via NeMo Curator.

Four-stage pipeline via XennaExecutor:
  CallHomeReaderStage → EnsureMonoStage → InferenceDiarizationStage → DERComputationStage

Usage:
    python tutorials/audio/callhome_diar/run.py --data-dir /path/to/callhome_eng0
    python tutorials/audio/callhome_diar/run.py --data-dir /path/to/callhome_eng0 --output-dir /path/to/output
    python tutorials/audio/callhome_diar/run.py --data-dir /path/to/callhome_eng0 --clean
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.audio.inference.speaker_diarization.stage import InferenceDiarizationStage
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask, EmptyTask
from nemo_curator.utils.atomic_io import write_json_atomically

COLLAR = 0.25
CKPT_HASH_KEY = "_ckpt_hash"
CKPT_ORDER_KEY = "_ckpt_order"
CKPT_SUCCESS = "_SUCCESS"
CKPT_RUN = "_RUN.json"


# ---------------------------------------------------------------------------
# Stage-boundary checkpointing
# ---------------------------------------------------------------------------


def _task_hash(task: AudioTask) -> str:
    """Derive a stable hash within one frozen CallHome file snapshot."""
    if not task.task_id:
        msg = "Cannot checkpoint a task before Curator assigns its task_id"
        raise ValueError(msg)
    return hashlib.sha256(task.task_id.encode()).hexdigest()[:16]


def _stage_ckpt_dir(checkpoint_dir: Path, stage_index: int, stage_name: str) -> Path:
    return checkpoint_dir / f"stage_{stage_index:02d}_{stage_name}"


def _save_task(directory: Path, h: str, task: AudioTask) -> None:
    """Write a single task checkpoint, keyed by its hash."""
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": task.task_id,
        "dataset_name": task.dataset_name,
        "data": dict(task.data),
        "_metadata": task._metadata,
    }
    write_json_atomically(directory / f"{h}.json", payload, indent=2)


def _load_task(path: Path) -> AudioTask:
    """Reconstruct a single AudioTask from a checkpoint file."""
    payload = json.loads(path.read_text())
    task = AudioTask(
        dataset_name=payload["dataset_name"],
        data=payload["data"],
        _metadata=payload.get("_metadata", {}),
    )
    task.task_id = payload["task_id"]
    return task


def _load_all_tasks(directory: Path) -> list[AudioTask]:
    """Load every task checkpoint in a stage directory."""
    if not directory.exists():
        return []
    tasks = [_load_task(p) for p in directory.glob("*.json")]
    return sorted(tasks, key=lambda task: task._metadata[CKPT_ORDER_KEY])


def _stage_complete(directory: Path) -> bool:
    return (directory / CKPT_SUCCESS).is_file()


def _mark_stage_complete(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json_atomically(directory / CKPT_SUCCESS, {})


def _bind_checkpoint_run(checkpoint_dir: Path, identity: dict[str, object]) -> None:
    """Refuse checkpoints created for different inputs or inference settings."""
    marker = checkpoint_dir / CKPT_RUN
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            msg = "Checkpoint input or configuration changed; rerun with --clean"
            raise RuntimeError(msg)
        return
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        msg = "Checkpoint provenance is missing; rerun with --clean"
        raise RuntimeError(msg)
    write_json_atomically(marker, identity, indent=2)


def _callhome_files(data_dir: Path, cha_dir: Path) -> list[dict[str, int | str]]:
    """Return an inexpensive identity for every matched audio/annotation pair."""
    files: list[dict[str, int | str]] = []
    for wav in sorted(data_dir.glob("*.wav")):
        cha = cha_dir / f"{wav.stem}.cha"
        if not cha.exists():
            continue
        for path in (wav, cha):
            stat = path.stat()
            files.append(
                {
                    "path": str(path.relative_to(data_dir)),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    return files


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sortformer diarization on CallHome English + DER evaluation.")
    p.add_argument("--data-dir", type=Path, required=True, help="CallHome-eng0 dataset root.")
    p.add_argument("--output-dir", type=Path, default=Path("output"), help="Root directory for all outputs.")
    p.add_argument("--model", default="nvidia/diar_streaming_sortformer_4spk-v2.1", help="HF Sortformer model id.")
    p.add_argument("--collar", type=float, default=COLLAR, help="Collar tolerance (seconds).")
    p.add_argument("--clean", action="store_true", help="Remove entire output directory before running.")
    p.add_argument("--chunk-len", type=int, default=340, help="Streaming chunk size in 80ms frames.")
    p.add_argument("--chunk-right-context", type=int, default=40, help="Right context frames.")
    p.add_argument("--fifo-len", type=int, default=40, help="FIFO queue size in frames.")
    p.add_argument("--spkcache-update-period", type=int, default=300, help="Speaker cache update period in frames.")
    p.add_argument("--spkcache-len", type=int, default=188, help="Speaker cache size in frames.")

    args = p.parse_args()
    out = args.output_dir
    args.rttm_out_dir = out / "rttm"
    args.results_json = out / "results.json"
    args.checkpoint_dir = out / "checkpoints"
    return args


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


@dataclass
class CallHomeReaderStage(ProcessingStage[EmptyTask, AudioTask]):
    """Discover CallHome WAV files with matching .cha annotations."""

    data_dir: str = ""
    cha_dir: str = ""
    filepath_key: str = "audio_filepath"
    name: str = "CallHomeReaderStage"

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.filepath_key]

    def num_workers_per_node(self) -> int:
        return 1

    def process(self, task: EmptyTask) -> list[AudioTask]:  # noqa: ARG002
        cha_path = Path(self.cha_dir)
        tasks: list[AudioTask] = []
        for wav in sorted(Path(self.data_dir).glob("*.wav")):
            fid = wav.stem
            if not (cha_path / f"{fid}.cha").exists():
                continue
            tasks.append(
                AudioTask(
                    data={self.filepath_key: str(wav), "session_name": fid},
                    dataset_name="callhome_eng0",
                )
            )
        return tasks


@dataclass
class EnsureMonoStage(ProcessingStage[AudioTask, AudioTask]):
    """Downmix stereo WAVs to mono 16 kHz via ffmpeg."""

    mono_dir: str = "mono"
    filepath_key: str = "audio_filepath"
    name: str = "EnsureMonoStage"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.filepath_key]

    def _ensure_mono(self, wav_path: str) -> str:
        mono_path = os.path.join(self.mono_dir, os.path.basename(wav_path))
        if os.path.exists(mono_path):
            return mono_path
        os.makedirs(self.mono_dir, exist_ok=True)
        subprocess.run(  # noqa: S603
            ["ffmpeg", "-i", wav_path, "-ac", "1", "-ar", "16000", "-y", mono_path],  # noqa: S607
            check=True,
            capture_output=True,
        )
        return mono_path

    def process(self, task: AudioTask) -> AudioTask:
        output_data = dict(task.data)
        output_data[self.filepath_key] = self._ensure_mono(task.data[self.filepath_key])
        return AudioTask(
            dataset_name=task.dataset_name,
            data=output_data,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )


@dataclass
class DERComputationStage(ProcessingStage[AudioTask, AudioTask]):
    """Compute Diarization Error Rate against CHA ground-truth annotations."""

    cha_dir: str = ""
    diar_segments_key: str = "diar_segments"
    der_metrics_key: str = "der_metrics"
    collar: float = 0.25
    name: str = "DERComputationStage"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.diar_segments_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.der_metrics_key]

    def validate_input(self, task: AudioTask) -> bool:
        if not hasattr(task, "data") or task.data is None:
            return False
        return self.diar_segments_key in task.data

    def process(self, task: AudioTask) -> AudioTask:
        cha_path = Path(self.cha_dir)
        output_data = dict(task.data)
        sess = output_data.get("session_name", "unknown")
        cha_file = cha_path / f"{sess}.cha"
        metrics = None
        if cha_file.exists():
            gt, uem_start, uem_end = self._parse_cha(cha_file)
            if gt and output_data.get(self.diar_segments_key):
                metrics = self._compute_der(gt, output_data[self.diar_segments_key], uem_start, uem_end)
        output_data[self.der_metrics_key] = metrics
        return AudioTask(
            dataset_name=task.dataset_name,
            data=output_data,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )

    @staticmethod
    def _parse_cha(path: Path) -> tuple[list[dict], float, float]:
        """Parse a CHA file → (segments, uem_start, uem_end)."""
        segs: list[dict] = []
        with open(path) as f:
            for line in f:
                m = re.match(r"^\*([A-Z]):\t", line)
                ts = re.search(r"\x15(\d+)_(\d+)\x15", line)
                if m and ts:
                    segs.append(
                        {"speaker": m.group(1), "start": int(ts.group(1)) / 1000, "end": int(ts.group(2)) / 1000}
                    )
        if not segs:
            return segs, 0.0, 0.0
        return segs, min(s["start"] for s in segs), max(s["end"] for s in segs)

    def _compute_der(  # noqa: C901, PLR0912
        self,
        gt: list[dict],
        pred: list[dict],
        uem_start: float,
        uem_end: float,
    ) -> dict | None:
        """Frame-level DER restricted to UEM region with collar tolerance."""
        if not gt or not pred:
            return None

        pred = [
            {"speaker": s["speaker"], "start": max(s["start"], uem_start), "end": min(s["end"], uem_end)}
            for s in pred
            if s["end"] > uem_start and s["start"] < uem_end
        ]
        pred = [s for s in pred if s["end"] > s["start"]]
        if not pred:
            return None

        collar_zones: list[tuple[float, float]] = []
        if self.collar > 0:
            for s in gt:
                collar_zones.append((s["start"] - self.collar, s["start"] + self.collar))
                collar_zones.append((s["end"] - self.collar, s["end"] + self.collar))

        def in_collar(t: float) -> bool:
            return any(lo <= t <= hi for lo, hi in collar_zones)

        # Greedy speaker mapping by overlap
        mv: Counter = Counter()
        for g in gt:
            for p in pred:
                ov = min(g["end"], p["end"]) - max(g["start"], p["start"])
                if ov > 0:
                    mv[(g["speaker"], p["speaker"])] += ov
        used, mapping = set(), {}
        for _v, gs, ps in sorted([(v, g, p) for (g, p), v in mv.items()], reverse=True):
            if gs not in mapping and ps not in used:
                mapping[gs] = ps
                used.add(ps)
        inv = {v: k for k, v in mapping.items()}

        # Frame-level scoring
        step = 0.01
        nf = int((uem_end - uem_start) / step) + 1
        gf: dict[int, set] = {}
        pf: dict[int, set] = {}
        for s in gt:
            for i in range(max(0, int((s["start"] - uem_start) / step)), min(nf, int((s["end"] - uem_start) / step))):
                gf.setdefault(i, set()).add(s["speaker"])
        for s in pred:
            mm = inv.get(s["speaker"], f"x_{s['speaker']}")
            for i in range(max(0, int((s["start"] - uem_start) / step)), min(nf, int((s["end"] - uem_start) / step))):
                pf.setdefault(i, set()).add(mm)

        miss = fa = conf = correct = total = 0
        for i in range(nf):
            t = uem_start + i * step
            if in_collar(t):
                continue
            gs = gf.get(i, set())
            ps = pf.get(i, set())
            if gs:
                total += len(gs)
                for s in gs:
                    if s in ps:
                        correct += 1
                    elif ps:
                        conf += 1
                    else:
                        miss += 1
            fa += len(ps - gs if gs else ps)

        ts = total * step
        if ts == 0:
            return None
        return {
            "der": (miss + fa + conf) * step / ts * 100,
            "miss": miss * step / ts * 100,
            "fa": fa * step / ts * 100,
            "conf": conf * step / ts * 100,
            "correct": correct * step / ts * 100,
            "gt_speech_s": ts,
            "pred_speech_s": sum(s["end"] - s["start"] for s in pred),
            "gt_speakers": len({s["speaker"] for s in gt}),
            "pred_speakers": len({s["speaker"] for s in pred}),
        }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _print_summary(results: list[dict], collar: float) -> None:
    n = len(results)
    print(f"\n{'=' * 60}")
    print(f"COMPLETED: {n} files evaluated (collar={collar}s)")
    print(f"{'=' * 60}", flush=True)
    if not results:
        return

    def avg(key: str) -> float:
        return sum(r[key] for r in results) / n

    total_gt = sum(r["gt_speech_s"] for r in results)

    def wavg(key: str) -> float:
        return sum(r[key] * r["gt_speech_s"] for r in results) / total_gt

    print(
        f"\n  Macro-avg  DER={avg('der'):.1f}%  Miss={avg('miss'):.1f}%  FA={avg('fa'):.1f}%  Conf={avg('conf'):.1f}%"
    )
    print(
        f"  Weighted   DER={wavg('der'):.1f}%  Miss={wavg('miss'):.1f}%  FA={wavg('fa'):.1f}%  Conf={wavg('conf'):.1f}%"
    )

    spk_match = sum(1 for r in results if r["gt_speakers"] == r["pred_speakers"])
    print(f"  Speaker count match: {spk_match}/{n} ({spk_match / n * 100:.0f}%)")

    by_der = sorted(results, key=lambda r: r["der"])
    print("\n  Best 5:", ", ".join(f"{r['file_id']}={r['der']:.1f}%" for r in by_der[:5]))
    print("  Worst 5:", ", ".join(f"{r['file_id']}={r['der']:.1f}%" for r in by_der[-5:]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _run_stages_with_checkpoints(  # noqa: C901, PLR0912, PLR0915
    stages: list[ProcessingStage],
    checkpoint_dir: Path,
) -> list[AudioTask]:
    """Execute stages one at a time with stage-boundary checkpointing.

    For each stage the flow is:
      1. Compute a content hash for every input task.
      2. Check the stage's output directory for existing ``<hash>.json`` files.
      3. Tasks whose hash already exists are loaded from disk (cached).
      4. Only the remaining tasks are sent through the executor.
      5. Newly produced outputs are saved to disk, keyed by the *input* hash.

    Complete stages are reused as a whole. A stage interrupted inside
    ``Pipeline.run`` is rerun as a whole because the executor returns its
    results only after that stage succeeds.
    """
    executor = XennaExecutor()
    current_tasks: list[AudioTask] | None = None
    t0 = time.time()

    for idx, stage in enumerate(stages):
        sdir = _stage_ckpt_dir(checkpoint_dir, idx, stage._name)

        if _stage_complete(sdir):
            cached = _load_all_tasks(sdir)
            logger.info(f"Stage {idx} ({stage._name}): loaded {len(cached)} cached tasks — skipping execution")
            current_tasks = cached
            continue

        # --- reader stage (no input tasks) ---
        if current_tasks is None:
            if sdir.exists():
                shutil.rmtree(sdir)

            logger.info(f"Running stage {idx}/{len(stages) - 1}: {stage._name}")
            stage_t0 = time.time()
            pipeline = Pipeline(name=f"stage_{idx}_{stage._name}", stages=[stage])
            output = pipeline.run(executor=executor)
            current_tasks = output or []

            for order, task in enumerate(current_tasks):
                h = _task_hash(task)
                task._metadata[CKPT_HASH_KEY] = h
                task._metadata[CKPT_ORDER_KEY] = order
                _save_task(sdir, h, task)
            _mark_stage_complete(sdir)
            logger.info(f"Stage {stage._name} done in {time.time() - stage_t0:.1f}s — {len(current_tasks)} tasks")
            continue

        # --- subsequent stages: split cached vs todo ---
        existing_hashes = {p.stem for p in sdir.glob("*.json")} if sdir.exists() else set()

        cached_tasks: list[AudioTask] = []
        todo_tasks: list[AudioTask] = []

        for task in current_tasks:
            h = task._metadata.get(CKPT_HASH_KEY) or _task_hash(task)
            if h in existing_hashes:
                cached_task = _load_task(sdir / f"{h}.json")
                cached_task._metadata[CKPT_ORDER_KEY] = task._metadata[CKPT_ORDER_KEY]
                cached_tasks.append(cached_task)
            else:
                task._metadata[CKPT_HASH_KEY] = h
                todo_tasks.append(task)

        if cached_tasks:
            logger.info(
                f"Stage {idx} ({stage._name}): {len(cached_tasks)} tasks already checkpointed, "
                f"{len(todo_tasks)} remaining"
            )

        if todo_tasks:
            logger.info(f"Running stage {idx}/{len(stages) - 1}: {stage._name} ({len(todo_tasks)} tasks)")
            stage_t0 = time.time()
            pipeline = Pipeline(name=f"stage_{idx}_{stage._name}", stages=[stage])
            output = pipeline.run(executor=executor, initial_tasks=todo_tasks)
            new_tasks = output or []

            for task in new_tasks:
                h = task._metadata.get(CKPT_HASH_KEY) or _task_hash(task)
                task._metadata[CKPT_HASH_KEY] = h
                _save_task(sdir, h, task)
                cached_tasks.append(task)

            logger.info(f"Stage {stage._name} done in {time.time() - stage_t0:.1f}s — {len(new_tasks)} new tasks")
        else:
            logger.info(f"Stage {idx} ({stage._name}): all tasks cached — skipping execution")

        cached_tasks.sort(key=lambda task: task._metadata[CKPT_ORDER_KEY])
        active_hashes = {task._metadata[CKPT_HASH_KEY] for task in cached_tasks}
        for path in sdir.glob("*.json"):
            if path.stem not in active_hashes:
                path.unlink()
        _mark_stage_complete(sdir)
        current_tasks = cached_tasks

    total = time.time() - t0
    logger.info(f"All stages done in {total / 60:.1f} min")
    return current_tasks or []


def _ensure_safe_clean(output_dir: Path, protected_path: Path) -> None:
    if protected_path.resolve().is_relative_to(output_dir.resolve()):
        msg = f"Refusing --clean because output directory contains input path: {protected_path}"
        raise ValueError(msg)


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    cha_dir = data_dir / "eng"
    rttm_out: Path = args.rttm_out_dir
    ckpt_dir: Path = args.checkpoint_dir

    if args.clean and args.output_dir.exists():
        _ensure_safe_clean(args.output_dir, data_dir)
        shutil.rmtree(args.output_dir)
        logger.info(f"Cleaned output directory: {args.output_dir}")
    rttm_out.mkdir(parents=True, exist_ok=True)

    _bind_checkpoint_run(
        ckpt_dir,
        {
            "version": 1,
            "data_dir": str(data_dir.resolve()),
            "source_files": _callhome_files(data_dir, cha_dir),
            "model": args.model,
            "collar": args.collar,
            "chunk_len": args.chunk_len,
            "chunk_right_context": args.chunk_right_context,
            "fifo_len": args.fifo_len,
            "spkcache_update_period": args.spkcache_update_period,
            "spkcache_len": args.spkcache_len,
        },
    )

    # Pre-check: how many files will the reader emit (same logic as CallHomeReaderStage)
    wavs_with_cha = [w for w in sorted(data_dir.glob("*.wav")) if (cha_dir / f"{w.stem}.cha").exists()]

    has_checkpoint = any(ckpt_dir.glob("stage_*"))
    if not wavs_with_cha and not has_checkpoint:
        print(
            f"No files to process: {len(list(data_dir.glob('*.wav')))} WAV(s) in {data_dir}, "
            f"need WAVs and matching {cha_dir}/<stem>.cha.",
            flush=True,
        )
        return
    print(f"Files to process: {len(wavs_with_cha)}", flush=True)

    ray_client = RayClient()
    ray_client.start()

    try:
        stages: list[ProcessingStage] = [
            CallHomeReaderStage(data_dir=str(data_dir), cha_dir=str(cha_dir)),
            EnsureMonoStage(mono_dir=str(args.output_dir / "mono")),
            InferenceDiarizationStage(
                model_id=args.model,
                rttm_out_dir=str(rttm_out),
                adapter_kwargs={
                    "chunk_len": args.chunk_len,
                    "chunk_right_context": args.chunk_right_context,
                    "fifo_len": args.fifo_len,
                    "spkcache_update_period": args.spkcache_update_period,
                    "spkcache_len": args.spkcache_len,
                    "inference_batch_size": 1,
                },
            ).with_(resources=Resources(gpus=1), batch_size=1),
            DERComputationStage(cha_dir=str(cha_dir), collar=args.collar),
        ]

        print("Starting pipeline with inter-stage checkpointing...", flush=True)
        output_tasks = _run_stages_with_checkpoints(stages, ckpt_dir)
    finally:
        ray_client.stop()

    output_tasks = output_tasks or []
    results = [
        {**task.data["der_metrics"], "file_id": task.data.get("session_name", "unknown")}
        for task in output_tasks
        if task.data.get("der_metrics") is not None
    ]

    _print_summary(results, args.collar)

    with open(args.results_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {args.results_json}")


if __name__ == "__main__":
    main()
