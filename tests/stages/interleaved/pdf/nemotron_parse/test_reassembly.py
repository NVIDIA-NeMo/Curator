# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import gc
import json
import weakref
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse import reassembly
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import identity_digest
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.tasks import InterleavedBatch
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    edit_page_rows,
    parsed_pages,
    partition,
    pdf,
    projected_ranges,
)


@pytest.mark.parametrize("first_range", [None, "text_only", "failed", "no_elements"])
def test_unordered_ranges_match_whole_document(tmp_path: Path, first_range: str | None):
    pages, split_size, whole_size = (130, 64, 200) if first_range is None else (2, 1, 2)
    entries = [pdf("long.pdf", pages)]
    outcomes = {first_range: {0}} if first_range else {}
    _, split = projected_ranges(tmp_path, entries, split_size, **outcomes)
    _, whole = projected_ranges(tmp_path, entries, whole_size, **outcomes)
    (document,) = PDFDocumentMergeStage().process_batch(split[::-1])
    (expected,) = PDFDocumentMergeStage().process_batch(whole)
    assert document.data.equals(expected.data)
    assert document._metadata["output_file_id"] == expected._metadata["output_file_id"]
    header, *rows = document.data.to_pylist()
    assert json.loads(header["text_content"])["num_pages"] == pages
    assert all(row["document_id"] for row in [header, *rows])
    assert [row["position"] for row in rows] == list(range(len(rows)))
    if first_range is None:
        assert len(rows) == 390


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "mutation", ["duplicate_chunk", "wrong_page", "missing_content", "wrong_version", "mixed_samples", "repeated_page"]
)
def test_declared_chunk_counts_do_not_hide_corruption(tmp_path: Path, mutation: str, stream: bool):
    manifest, tasks = projected_ranges(tmp_path, [pdf("long.pdf", 2)], 1)
    chunk = tasks[-1]
    if mutation == "duplicate_chunk":
        tasks.append(copy.deepcopy(chunk))
    elif mutation == "wrong_version":
        chunk._metadata["pdf_chunk"]["source_version"] = "wrong-version"
    else:
        with edit_page_rows(chunk, renumber=mutation == "missing_content") as (info, rows):
            if mutation == "wrong_page":
                rows[1]["page_number"] = 500
            elif mutation == "missing_content":
                rows.pop(1)
            elif mutation == "mixed_samples":
                for row in rows:
                    row["sample_id"] = "different_sample"
            else:
                for task in tasks:
                    task._metadata["pdf_chunk"]["selection_sha256"] = identity_digest([0, 0])
                chunk._metadata["pdf_chunk"]["page_indices"] = [0]
                info["page_outcomes"][0]["page_number"] = 0
                for row in rows[1:]:
                    row["page_number"] = 0
    merge = PDFDocumentMergeStage(manifest_path=str(manifest) if stream else None)
    with pytest.raises(ValueError, match=r"PDF|Chunk|outcome|page|document"):
        merge.process_batch(tasks)


def test_noncontiguous_physical_pages_preserve_selection_order(tmp_path: Path):
    _, projected = projected_ranges(tmp_path, [{"file_name": "a.pdf", "selected_page_indices": [19, 2, 7, 0]}], 2)
    result = PDFDocumentMergeStage().process_batch(list(reversed(projected)))[0]
    rows = result.to_pyarrow().to_pylist()
    assert [row["page_number"] for row in rows[1:]][::3] == [19, 2, 7, 0]
    assert [x["page_number"] for x in json.loads(rows[0]["text_content"])["page_outcomes"]] == [19, 2, 7, 0]


def test_failures_and_zero_extracted_elements_remain_accounted(tmp_path: Path):
    _, ranges = projected_ranges(tmp_path, [pdf("long.pdf", 130)], failed={64}, no_elements={65})
    (result,) = PDFDocumentMergeStage().process_batch(ranges)
    rows = result.to_pyarrow().to_pylist()
    outcomes = json.loads(rows[0]["text_content"])["page_outcomes"]
    assert outcomes[64] == {"page_number": 64, "status": "failed", "element_count": 1}
    assert outcomes[65] == {"page_number": 65, "status": "success", "element_count": 0}
    assert any(row.get("materialize_error") for row in rows if row.get("page_number") == 64)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong", "wrong_document"])
def test_postprocessing_verifies_actual_physical_identity(tmp_path: Path, mutation: str):
    _, (source,) = partition(tmp_path, [pdf("a.pdf", 3)])
    batch = parsed_pages(source, lambda _page: {})
    rows = batch.data.drop(["url"]).to_pylist()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "wrong":
        rows[-1]["page_number"] = 99
    else:
        rows[-1]["document_id"] = "another-document"
    batch.data = pa.Table.from_pylist(rows)
    with pytest.raises(ValueError, match=r"Missing|physical"):
        NemotronParsePostprocessStage().process(batch)


def test_merge_receives_ranges_in_batches():
    with pytest.raises(RuntimeError, match="process_batch"):
        PDFDocumentMergeStage().process(None)


@pytest.mark.parametrize("order", ["task_order", "reversed", "interleaved"])
def test_ranges_arriving_one_at_a_time_in_any_order_match_whole_documents(tmp_path: Path, order: str):
    entries = [pdf("short.pdf", 3), pdf("long.pdf", 11), pdf("tail.pdf", 2), pdf("wide.pdf", 7)]
    outcomes = {"failed": {2}, "no_elements": {5}}
    manifest, ranges = projected_ranges(tmp_path, entries, 4, **outcomes)
    _, unsplit = projected_ranges(tmp_path, entries, 64, **outcomes)
    held_range = weakref.ref(ranges[1])
    documents = [PDFDocumentMergeStage().process_batch([chunk])[0] for chunk in unsplit]
    whole = {doc._metadata["output_file_id"]: doc for doc in documents}
    arrivals = {"task_order": ranges, "reversed": ranges[::-1], "interleaved": ranges[1::2] + ranges[-2::-2]}[order]
    assert len({id(arrival) for arrival in arrivals}) == len(ranges) > len(whole)
    stage = PDFDocumentMergeStage(manifest_path=str(manifest))
    assert_streamed_documents(stage, arrivals, whole)
    del ranges, arrivals
    if held_range() is not None:
        gc.collect()
    assert held_range() is None


def assert_streamed_documents(
    stage: PDFDocumentMergeStage, arrivals: list[InterleavedBatch], whole: dict[str, InterleavedBatch]
) -> None:
    remaining = Counter(arrival._metadata["pdf_document_id"] for arrival in arrivals)
    merged, waiting_pages = {}, Counter()
    for arrival in arrivals:
        document_id = arrival._metadata["pdf_document_id"]
        remaining[document_id] -= 1
        emitted = stage.process_batch([arrival])
        # A document appears with its last range, never earlier and never partially.
        assert len(emitted) == (remaining[document_id] == 0)
        merged.update({document._metadata["output_file_id"]: document for document in emitted})
        waiting_pages[document_id] += len(arrival._metadata["pdf_chunk"]["page_indices"])
        if emitted:
            del waiting_pages[document_id]
        assert {key: count for key, (count, _, _) in stage._held.items()} == waiting_pages
        for count, _, held in stage._held.values():
            assert count == sum(len(task._metadata["pdf_chunk"]["page_indices"]) for task in held.values())
    assert not stage._held
    assert merged.keys() == whole.keys()
    for output_id, document in merged.items():
        assert document.data.equals(whole[output_id].data)
        assert document._metadata == whole[output_id]._metadata


def test_streaming_merge_bounds_interleaved_ranges_and_releases_completed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest, (a1, a2, b1, b2, c1, c2) = projected_ranges(
        tmp_path, [pdf("a.pdf", 2), pdf("b.pdf", 2), pdf("c.pdf", 2)], 1
    )

    def size(*tasks: InterleavedBatch) -> int:
        return sum(task.to_pyarrow().get_total_buffer_size() for task in tasks)

    budget = max(size(a1, b1), size(a1, a2), size(b1, b2), size(c1, c2))
    monkeypatch.setattr(reassembly, "_MERGE_BUFFER_BYTES", budget)
    merger = PDFDocumentMergeStage(manifest_path=str(manifest))
    assert merger.process_batch([a1]) == []
    assert merger.process_batch([b1]) == []
    with pytest.raises(MemoryError, match=r"Streaming PDF merge.*limit"):
        merger.process_batch([c1])

    fresh = PDFDocumentMergeStage(manifest_path=str(manifest))
    for first, last in ((a1, a2), (b1, b2), (c1, c2)):
        assert fresh.process_batch([first]) == []
        assert len(fresh.process_batch([last])) == 1


def test_streaming_merge_rejects_a_single_oversize_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest, (task,) = projected_ranges(tmp_path, [pdf("a.pdf", 1)], 1)
    monkeypatch.setattr(reassembly, "_MERGE_BUFFER_BYTES", task.to_pyarrow().get_total_buffer_size() - 1)
    with pytest.raises(MemoryError, match=r"Streaming PDF merge.*limit"):
        PDFDocumentMergeStage(manifest_path=str(manifest)).process_batch([task])


def test_incomplete_document_is_never_emitted(tmp_path: Path):
    manifest, ranges = projected_ranges(tmp_path, [pdf("long.pdf", 130)], 64)
    stage = PDFDocumentMergeStage(manifest_path=str(manifest))
    assert stage.process_batch(ranges[:-1]) == []
    assert stage.process_batch([]) == []


@pytest.mark.parametrize("arrival", ["while_held", "after_its_document_merged", "single_range_document"])
def test_range_arriving_twice_is_rejected(tmp_path: Path, arrival: str):
    pages = 3 if arrival == "single_range_document" else 130
    manifest, ranges = projected_ranges(tmp_path, [pdf("a.pdf", pages)], 64)
    stage = PDFDocumentMergeStage(manifest_path=str(manifest))
    delivered = ranges[:1] if arrival == "while_held" else ranges
    assert len(stage.process_batch(copy.deepcopy(delivered))) == (arrival != "while_held")
    with pytest.raises(ValueError, match="nonoverlapping ranges"):
        stage.process_batch([ranges[0]])


def test_single_range_documents_pass_straight_through(tmp_path: Path):
    manifest, ranges = projected_ranges(tmp_path, [pdf(f"{index}.pdf", 2) for index in range(6)], 4)
    stage = PDFDocumentMergeStage(manifest_path=str(manifest))
    for arrival in ranges:
        (document,) = stage.process_batch([arrival])
        assert json.loads(document.data["text_content"][0].as_py())["num_pages"] == 2
        assert document.data.equals(arrival.data)
        positions = arrival.data["position"].chunk(0).buffers()[1]
        assert document.data["position"].chunk(0).buffers()[1].address == positions.address
        assert not stage._held


@pytest.mark.parametrize("mutation", ["last", "binary", "whitespace"])
def test_single_range_normalizes_header(tmp_path: Path, mutation: str):
    _, (chunk,) = projected_ranges(tmp_path, [pdf("a.pdf", 2)])
    expected = chunk.data
    rows = expected.to_pylist()
    if mutation == "last":
        rows.append(rows.pop(0))
    elif mutation == "binary":
        rows[0]["binary_content"] = b"unexpected"
    else:
        rows[0]["text_content"] += " "
    chunk.data = pa.Table.from_pylist(rows, schema=expected.schema)
    (document,) = PDFDocumentMergeStage().process_batch([chunk])
    assert document.data.equals(expected)


def test_single_range_still_verifies_selection(tmp_path: Path):
    _, (chunk,) = projected_ranges(tmp_path, [pdf("a.pdf", 2)])
    chunk._metadata["pdf_chunk"]["selection_sha256"] = identity_digest([1, 0])
    with pytest.raises(ValueError, match="substituted PDF page selection"):
        PDFDocumentMergeStage().process_batch([chunk])


@pytest.mark.parametrize("length", [0, 1, 3])
def test_merge_accepts_ray_numpy_groups(tmp_path: Path, length: int):
    entries = [pdf("a.pdf", length)] if length else []
    _, projected = projected_ranges(tmp_path, entries, 1)
    result = PDFDocumentMergeStage().process_batch(np.array(projected, dtype=object))
    if length:
        assert json.loads(result[0].data["text_content"][0].as_py())["num_pages"] == length
    else:
        assert result == []


def test_contiguous_positions_do_not_hide_reversed_physical_pages(tmp_path: Path):
    _, (chunk,) = projected_ranges(tmp_path, [{"file_name": "a.pdf", "selected_page_indices": [19, 2, 7, 0]}], 4)
    with edit_page_rows(chunk, renumber=True) as (_, rows):
        rows[1:] = reversed(rows[1:])
    with pytest.raises(ValueError, match="selection order"):
        PDFDocumentMergeStage().process_batch([chunk])


def test_fanout_does_not_repeat_other_documents_metadata(tmp_path: Path):
    _, output = projected_ranges(tmp_path, [pdf(f"{i}.pdf") for i in range(4)])
    for task in output:
        assert "pdf_page_chunks" not in task._metadata
        assert task._metadata["source_files"] == [task._metadata["pdf_chunk"]["source_locator"]]
