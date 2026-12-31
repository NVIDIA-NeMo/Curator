# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish each page-range PDF as one sample once all of its ranges are extracted."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from loguru import logger

from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import InterleavedBatch

if TYPE_CHECKING:
    from nemo_curator.utils.performance_utils import StagePerfStats

_MERGE_BUFFER_BYTES = 512 * 1024**2


def _replace(table: pa.Table, name: str, values: range | list[str]) -> pa.Table:
    index = table.schema.get_field_index(name)
    column = table.schema.field(index)
    return table.set_column(index, column, pa.array(values, type=column.type))


def _merge(name: str, ranges: dict[int, tuple[int, pa.Table]], total: int) -> pa.Table:
    """Join ranges under the first header and number elements as one whole-document task would."""
    tables = [table for _, (_, table) in sorted(ranges.items())]
    infos = [json.loads(table["text_content"][0].as_py()) for table in tables]
    outcomes = [outcome for info in infos for outcome in info["page_outcomes"]]
    identities = [{key: info[key] for key in info.keys() - {"num_pages", "page_outcomes"}} for info in infos]
    if (
        [outcome["page_number"] for outcome in outcomes] != list(range(total))
        or any(table["modality"][0].as_py() != "metadata" for table in tables)
        or any(identity != identities[0] for identity in identities)
    ):
        msg = f"Page ranges of {name} must be contiguous, nonoverlapping and from one document"
        raise ValueError(msg)
    content = pa.concat_tables([table.slice(1) for table in tables])
    info = json.dumps({**infos[0], "num_pages": total, "page_outcomes": outcomes})
    header = _replace(tables[0].slice(0, 1), "text_content", [info])
    return pa.concat_tables([header, _replace(content, "position", range(len(content)))])


@dataclass
class PDFDocumentMergeStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Merge the page ranges of each split PDF into one sample within a single actor.

    Each document's ``page_start``/``page_stop`` range and ``selected_pages`` total come from the
    partitioned entries in ``source_files``. A range that covers the whole selection passes through
    unchanged. Other ranges are copied and held, within 512 MiB of Arrow buffers, until the document
    is complete. Each output holds every document its input completed. Held ranges do not survive an
    actor restart, so the stage neither restarts nor supports checkpoint resumption.
    """

    name: str = "pdf_document_merge"
    is_resumable: bool = False
    _held: dict[str, dict[int, tuple[int, pa.Table]]] = field(default_factory=dict, init=False, repr=False)
    _held_bytes: int = field(default=0, init=False, repr=False)
    _completed: set[str] = field(default_factory=set, init=False, repr=False)
    _perf: list[StagePerfStats] = field(default_factory=list, init=False, repr=False)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        return {
            RayStageSpecKeys.IS_ACTOR_STAGE: True,
            RayStageSpecKeys.RAY_REMOTE_ARGS: {"max_restarts": 0, "max_task_retries": 0},
        }

    def num_workers(self) -> int | None:
        return 1

    def _hold(self, name: str, entry: dict[str, Any], document: pa.Table) -> pa.Table | None:
        ranges = self._held.get(name, {})
        start = entry["page_start"]
        if name in self._completed or start in ranges:
            msg = f"Duplicate page range starting at {start} for {name}"
            raise ValueError(msg)
        # A slice would keep every buffer of its input task alive.
        document = document.take(pa.array(range(len(document))))
        held_bytes = self._held_bytes + document.get_total_buffer_size()
        if held_bytes > _MERGE_BUFFER_BYTES:
            msg = (
                f"PDF merge needs {held_bytes:,} bytes of Arrow buffers (limit {_MERGE_BUFFER_BYTES:,}) "
                f"while holding {name!r}. Lower max_pages or move very long PDFs to a smaller manifest."
            )
            raise MemoryError(msg)
        ranges[start] = (entry["page_stop"], document)
        self._held[name], self._held_bytes = ranges, held_bytes
        if sum(stop - begin for begin, (stop, _) in ranges.items()) < entry["selected_pages"]:
            return None
        del self._held[name]
        self._held_bytes -= sum(table.get_total_buffer_size() for _, table in ranges.values())
        self._completed.add(name)
        return _merge(name, ranges, entry["selected_pages"])

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
        entries = {entry["file_name"]: entry for entry in map(json.loads, task._metadata["source_files"])}
        table = task.to_pyarrow()
        completed = []
        offset = 0
        for name, rows in groupby(table["pdf_name"].to_pylist()):
            size = sum(1 for _ in rows)
            document, offset = table.slice(offset, size), offset + size
            entry = entries[name]
            if entry["page_start"] == 0 and entry["page_stop"] == entry["selected_pages"]:
                completed.append(document)
            elif (merged := self._hold(name, entry, document)) is not None:
                completed.append(merged)
        # Carry the records of inputs that completed nothing so summed pipeline metrics stay complete.
        self._perf.extend(task._stage_perf)
        if not completed:
            return None
        perf, self._perf = self._perf, []
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.concat_tables(completed),
            _metadata=task._metadata,
            _stage_perf=perf,
        )

    def teardown(self) -> None:
        if self._held:
            logger.error("PDF merge stopped with {} incomplete documents: {}", len(self._held), sorted(self._held))
