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

"""NeMo Curator stages: read pairs, SNS, EEE, projection training, and datablend ranking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.stages.text.io.writer import JsonlWriter
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils.atomic_io import write_json_atomically
from omnifuse_tutorial.config import EMBEDDING_DIM
from omnifuse_tutorial.data import cosine, load_records

if TYPE_CHECKING:
    from pathlib import Path

    from nemo_curator.backends.base import NodeInfo, WorkerMetadata
    from nemo_curator.tasks import EmptyTask
    from omnifuse_tutorial.config import ExperimentConfig


@dataclass
class _ModelStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Keeps its models resident across tasks; `sharded` writes per-shard outputs for the parallel step."""

    config: ExperimentConfig
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0, gpus=1.0))
    sharded: bool = False
    workers: int | None = None
    _engine: Any = field(default=None, init=False, repr=False)

    def num_workers(self) -> int | None:
        return self.workers

    def _output_dir(self, metadata: dict[str, Any], step: str) -> Path:
        directory = self.config.run_dir / step
        if not self.sharded:
            return directory
        directory = directory / "shards" / f"{metadata['shard_index']:05d}"
        metadata[f"{step}_shard_dir"] = str(directory)
        return directory


@dataclass
class PairManifestReaderStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    name = "PairManifestReader"
    config: ExperimentConfig
    sharded: bool = False

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["pair_id", "raw_path", "annotation", "modality"]

    def is_fanout_stage(self) -> bool:
        return self.sharded

    def process(self, _task: EmptyTask | DocumentBatch | None) -> DocumentBatch | list[DocumentBatch]:
        experiment = self.config.experiment_id
        records = load_records(self.config.data_pools)
        if not self.sharded:
            return DocumentBatch(
                dataset_name=experiment,
                data=pd.DataFrame.from_records(records),
                _metadata={"experiment_id": experiment},
            )
        if not records:
            msg = "Parallel SNS/EEE requires at least one input record"
            raise ValueError(msg)
        starts = range(0, len(records), size := self.config.parallelism.records_per_shard)
        return [
            DocumentBatch(
                dataset_name=experiment,
                data=pd.DataFrame.from_records(records[start : start + size]),
                _metadata={"experiment_id": experiment, "shard_index": index, "shard_count": len(starts)},
            )
            for index, start in enumerate(starts)
        ]


@dataclass
class SNSStage(_ModelStage):
    name = "SNS"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["pair_id", "annotation", "modality"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["sns_annotation", "sns_raw_text"]

    def setup_on_node(
        self,
        _node_info: NodeInfo | None = None,
        _worker_metadata: WorkerMetadata | None = None,
    ) -> None:
        from omnifuse_tutorial.sns import SNS

        SNS(self.config).download()

    def setup(self, _worker: WorkerMetadata | None = None) -> None:
        from omnifuse_tutorial.sns import SNS

        self._engine = SNS(self.config)
        self._engine.load()

    def process(self, task: DocumentBatch) -> DocumentBatch:
        records = task.to_pyarrow().to_pylist()
        results = [self._engine.process_record(record) for record in records]
        metadata = dict(task._metadata)
        manifest_dir = self._output_dir(metadata, "sns")
        manifest = manifest_dir / "manifest.jsonl"
        manifest_batch = DocumentBatch(
            dataset_name=task.dataset_name,
            data=pd.DataFrame.from_records([row for _, row in results]),
        )
        JsonlWriter(path=str(manifest_dir), mode="ignore").write_data(manifest_batch, str(manifest))
        task.data = pd.DataFrame.from_records([record for record, _ in results])
        task._metadata = {**metadata, "sns_manifest_path": str(manifest)}
        return task


@dataclass
class EEEEmbeddingStage(_ModelStage):
    name = "EEEEmbedding"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["pair_id", "sns_annotation", "modality"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def setup_on_node(
        self,
        _node_info: NodeInfo | None = None,
        _worker_metadata: WorkerMetadata | None = None,
    ) -> None:
        from omnifuse_tutorial.eee import EEEBackend

        EEEBackend(self.config.eee).download({pool.modality for pool in self.config.data_pools})

    def setup(self, _worker: WorkerMetadata | None = None) -> None:
        from omnifuse_tutorial.eee import EEEBackend

        self._engine = EEEBackend(self.config.eee)
        self._engine.load({pool.modality for pool in self.config.data_pools})

    def process(self, task: DocumentBatch) -> DocumentBatch:
        records, errors, metadata = task.to_pyarrow().to_pylist(), [], dict(task._metadata)
        experts = list(self.config.eee.experts)
        for expert in experts:
            prefix = expert.replace("-", "_")
            for side in ("raw", "annotation"):
                col = f"{prefix}_{side}_embedding"
                for record in records:
                    record[col] = self._embed(record, expert, side, errors).astype(np.float64).tolist()
        directory = self._output_dir(metadata, "embeddings")
        errors_path = directory / "errors.json"
        write_json_atomically(errors_path, errors, indent=2, sort_keys=True)
        summary = {
            "pair_ids": [record["pair_id"] for record in records],
            "modalities": [record["modality"] for record in records],
            "experts": experts,
            "embedding_dim": EMBEDDING_DIM,
            "error_count": len(errors),
            "errors_path": str(errors_path),
        }
        metadata_path = directory / "metadata.json"
        write_json_atomically(metadata_path, summary, indent=2, sort_keys=True)
        paths = {"embedding_metadata_path": str(metadata_path), "embedding_errors_path": str(errors_path)}
        task.data = pd.DataFrame.from_records(records)
        task._metadata = {**metadata, **paths}
        return task

    def _embed(self, record: dict[str, Any], expert: str, side: str, errors: list[dict[str, str]]) -> np.ndarray:
        """Embed one side of a pair; failures become zero vectors listed in errors.json."""
        try:
            return (self._engine.embed_raw if side == "raw" else self._engine.embed_annotation)(record, expert)
        except Exception as exc:  # noqa: BLE001
            pair_id, kind = str(record.get("pair_id", "unknown")), type(exc).__name__
            logger.warning("[{}] {} {} embedding failed, using zero vector: {}: {}", pair_id, expert, side, kind, exc)
            modality = str(record.get("modality", "unknown"))
            errors.append(
                {
                    "pair_id": pair_id,
                    "modality": modality,
                    "expert": expert,
                    "side": side,
                    "type": kind,
                    "message": str(exc)[:1000],
                }
            )
            return np.zeros(EMBEDDING_DIM)


@dataclass
class ProjectionTrainingStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    name = "ProjectionTraining"
    config: ExperimentConfig

    def __post_init__(self) -> None:
        self.resources = Resources(cpus=1.0, gpus=float(self.config.projection.num_gpus))

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["projected_embedding", "annotation_embedding"]

    def process(self, task: DocumentBatch) -> DocumentBatch:
        from omnifuse_tutorial.projection import train_projection

        embeddings_meta = self.config.run_dir / "embeddings" / "metadata.json"
        experts = (
            json.loads(embeddings_meta.read_text(encoding="utf-8"))["experts"]
            if embeddings_meta.exists()
            else list(self.config.eee.experts)
        )
        table = task.to_pyarrow()
        records = table.to_pylist()
        raw_embeddings = {
            expert: np.asarray(
                table.column(f"{expert.replace('-', '_')}_raw_embedding").to_pylist(), dtype=np.float64
            )
            for expert in experts
        }
        annotation_embeddings = {
            expert: np.asarray(
                table.column(f"{expert.replace('-', '_')}_annotation_embedding").to_pylist(), dtype=np.float64
            )
            for expert in experts
        }
        output = self.config.run_dir / "projection"
        result = train_projection(
            self.config.projection,
            experts,
            raw_embeddings,
            annotation_embeddings,
            [str(record.get("modality", "")) for record in records],
            weights_path=output / "model.pt",
        )
        model_path = output / "model.json"
        loss_path = output / "loss_history.json"
        metrics_path = output / "metrics.json"
        write_json_atomically(model_path, result["model"], indent=2, sort_keys=True)
        write_json_atomically(loss_path, {"loss": result["loss"]}, indent=2, sort_keys=True)
        write_json_atomically(metrics_path, {"recall_at_10": result["recall"]}, indent=2, sort_keys=True)

        expert_cols = {
            f"{expert.replace('-', '_')}_{side}_embedding" for expert in experts for side in ("raw", "annotation")
        }
        projected_records = [
            {
                **{key: value for key, value in record.items() if key not in expert_cols},
                "projected_embedding": projected.astype(np.float64).tolist(),
                "annotation_embedding": annotation.astype(np.float64).tolist(),
            }
            for record, projected, annotation in zip(records, result["projected"], result["annotations"], strict=True)
        ]
        paths = {
            "projection_model_path": str(model_path),
            "projection_loss_path": str(loss_path),
            "projection_metrics_path": str(metrics_path),
        }
        task.data = pd.DataFrame.from_records(projected_records)
        task._metadata = {**task._metadata, **paths}
        return task


@dataclass
class DatablendRankingStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    name = "DatablendRanking"
    config: ExperimentConfig
    _engine: Any = field(default=None, init=False, repr=False)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["projected_embedding"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["rank", "score"]

    def _anchor_expert(self) -> str:
        model_path = self.config.run_dir / "projection" / "model.json"
        if model_path.exists():
            return str(json.loads(model_path.read_text(encoding="utf-8"))["anchor_expert"])
        return "text-based" if "text-based" in self.config.eee.experts else self.config.eee.experts[0]

    def setup_on_node(
        self,
        _node_info: NodeInfo | None = None,
        _worker_metadata: WorkerMetadata | None = None,
    ) -> None:
        from omnifuse_tutorial.eee import EEEBackend

        EEEBackend(self.config.eee).download((), experts=[self._anchor_expert()])

    def setup(self, _worker: WorkerMetadata | None = None) -> None:
        from omnifuse_tutorial.eee import EEEBackend

        self._engine = EEEBackend(self.config.eee)
        self._engine.load((), experts=[self._anchor_expert()])

    def process(self, task: DocumentBatch) -> DocumentBatch:
        blend = self.config.datablend
        table = task.to_pyarrow()
        records = table.to_pylist()
        projected_rows = np.asarray(table.column("projected_embedding").to_pylist(), dtype=np.float64)
        model_path = self.config.run_dir / "projection" / "model.json"
        anchor = json.loads(model_path.read_text(encoding="utf-8"))["anchor_expert"]
        query = self._engine.embed_query(blend.query, anchor)
        ranked = []
        for index, (record, projected) in enumerate(zip(records, projected_rows, strict=True)):
            raw_meta = record.get("metadata")
            if isinstance(raw_meta, str) and raw_meta:
                record_meta = json.loads(raw_meta)
            else:
                record_meta = raw_meta if isinstance(raw_meta, dict) else {}
            ranked.append(
                {
                    "score": cosine(projected, query),
                    "pair_id": record["pair_id"],
                    "pool": record["pool"],
                    "modality": record["modality"],
                    "raw_path": record["raw_path"],
                    "raw_text": next(
                        (
                            v.strip()
                            for k in ("sns_raw_text", "raw_text")
                            if isinstance(v := record.get(k), str) and v.strip()
                        ),
                        None,
                    ),
                    "annotation": record.get("sns_annotation") or record.get("annotation"),
                    "original_annotation": record.get("annotation"),
                    "source_index": index,
                    "metadata": record_meta,
                }
            )
        ranked.sort(key=lambda row: row["score"], reverse=True)
        for rank, row in enumerate(ranked, start=1):
            row["rank"] = rank
        selected = ranked
        if blend.top_k is not None:
            selected = ranked[: blend.top_k]
        elif blend.blend_fraction is not None:
            selected = ranked[: max(1, int(len(ranked) * blend.blend_fraction))]
        output = self.config.run_dir / "datablend"
        ranked_path = output / "datablend_ranked.jsonl"
        ranked_batch = DocumentBatch(dataset_name=task.dataset_name, data=pd.DataFrame.from_records(ranked))
        JsonlWriter(path=str(output), mode="ignore").write_data(ranked_batch, str(ranked_path))
        task.data = pd.DataFrame.from_records(selected)
        task._metadata = {
            **task._metadata,
            "datablend_ranked_path": str(ranked_path),
            "datablend_size": len(selected),
        }
        return task
