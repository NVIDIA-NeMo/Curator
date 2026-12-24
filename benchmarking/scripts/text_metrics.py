# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text-volume measurements for benchmarks with one output task per input batch."""

import time
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.deduplication.id_generator import IdGeneratorBase
from nemo_curator.stages.text.io.reader.base import BaseFileReader
from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask

VOLUME_KEYS = ("num_input_documents", "num_output_documents", "input_text_bytes", "output_text_bytes")


@dataclass
class MeasureText(ProcessingStage[DocumentBatch, DocumentBatch]):
    boundary: str
    text_field: str = "text"

    def __post_init__(self):
        self.name = f"measure_{self.boundary}_text"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.text_field]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.text_field]

    def process(self, task: DocumentBatch) -> DocumentBatch:
        texts = task.data[self.text_field]
        if isinstance(texts, pa.ChunkedArray) and (
            pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)
        ):
            if texts.null_count:
                msg = "Text measurement requires non-null strings in the text column"
                raise TypeError(msg)
            # Validate before counting: Arrow buffers can contain unchecked invalid UTF-8.
            texts.validate(full=True)
            text_bytes = pc.sum(pc.binary_length(texts)).as_py() or 0
        else:
            if isinstance(texts, pa.ChunkedArray):
                texts = texts.to_pylist()
            text_bytes = 0
            for text in texts:
                if not isinstance(text, str):
                    msg = "Text measurement requires non-null strings in the text column"
                    raise TypeError(msg)
                text_bytes += len(text.encode("utf-8"))
        task._metadata = {
            **task._metadata,
            "text_volume": {
                **task._metadata.get("text_volume", {}),
                f"num_{self.boundary}_documents": task.num_items,
                f"{self.boundary}_text_bytes": text_bytes,
            },
        }
        return task


@dataclass
class MeasureWrittenText(ProcessingStage[FileGroupTask, FileGroupTask]):
    input_reader: BaseFileReader
    output_filetype: str
    text_field: str = "text"
    name: str = "measure_written_text"

    def process(self, task: FileGroupTask) -> FileGroupTask:
        output_reader = {
            "jsonl": lambda: JsonlReaderStage(
                read_kwargs={"engine": "pandas", "dtype": False, "convert_dates": False}
            ),
            "parquet": ParquetReaderStage,
        }[self.output_filetype]()
        counts = {}
        for boundary, reader, paths in (
            ("input", self.input_reader, task._metadata["source_files"]),
            ("output", output_reader, task.data),
        ):
            # Read payloads only after execution; do not regenerate IDs or rerun filters.
            data = reader.read_data(paths, reader.read_kwargs, fields=None)
            if boundary == "output" and len(data) == 0:
                counts.update(num_output_documents=0, output_text_bytes=0)
                continue
            batch = DocumentBatch(dataset_name=task.dataset_name, data=data)
            MeasureText(boundary, self.text_field).process(batch)
            counts.update(batch._metadata["text_volume"])
        return FileGroupTask(dataset_name=task.dataset_name, data=task.data, _metadata={"text_volume": counts})


def measure_written_text(  # noqa: PLR0913
    tasks: list[FileGroupTask],
    executor: object,
    input_reader: BaseFileReader,
    output_filetype: str,
    *,
    text_field: str = "text",
    preserve_document_count: bool = False,
) -> dict:
    """Reread only completed source/output groups after the primary timer stops."""
    started = time.perf_counter()
    if not tasks:
        msg = "No completed document batches to measure"
        raise ValueError(msg)
    seen = set()
    for task in tasks:
        sources = task._metadata["source_files"]
        if not sources or not task.data or len(set(sources)) != len(sources) or any(path in seen for path in sources):
            msg = "Post-run measurement requires disjoint, non-empty source/output file groups"
            raise ValueError(msg)
        seen.update(sources)
    pipeline = Pipeline(
        name="post_run_text_measurement",
        stages=[MeasureWrittenText(input_reader, output_filetype, text_field)],
    )
    measured = pipeline.run(
        executor,
        initial_tasks=[
            FileGroupTask(
                dataset_name=task.dataset_name,
                data=list(task.data),
                _metadata={"source_files": list(task._metadata["source_files"])},
            )
            for task in tasks
        ],
    )
    result = collect_text_metrics(measured, preserve_document_count=preserve_document_count)
    result["text_measurement_time_s"] = time.perf_counter() - started
    return result


def collect_text_metrics(tasks: list[FileGroupTask], *, preserve_document_count: bool = False) -> dict[str, int]:
    if not tasks:
        msg = "No completed document batches to measure"
        raise ValueError(msg)
    metrics = dict.fromkeys(VOLUME_KEYS, 0)
    # Empty batches must remain tasks through the reader/filter/writer graph.
    for task in tasks:
        counts = task._metadata["text_volume"]
        if preserve_document_count and counts["num_input_documents"] != counts["num_output_documents"]:
            msg = "Normalization changed the document count"
            raise ValueError(msg)
        if counts["num_output_documents"] > counts["num_input_documents"]:
            msg = "Filtering expanded the document count"
            raise ValueError(msg)
        for key in metrics:
            metrics[key] += counts[key]
    return metrics


def count_registry_documents(path: str | None) -> int | None:
    """Count actually allocated document IDs, not files, from a completed workflow."""
    if path is None:
        return None
    registry = IdGeneratorBase.from_disk(path)
    count = 0
    previous_end = -1
    for start, end in sorted(registry.batch_registry.values()):
        if not isinstance(start, int) or not isinstance(end, int) or start <= previous_end or end < start - 1:
            msg = "Invalid or overlapping document ranges in ID registry"
            raise ValueError(msg)
        count += end - start + 1
        previous_end = end
    return count
