# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import ANY, Mock, call, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse import validation
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    TEST_OUTPUT_VERSION,
    edit_page_rows,
    page_output_writer,
    page_validator,
    pdf,
    projected_ranges,
)


class WrittenPDFs:
    """Two real writer outputs and the independent inventory used to validate them."""

    def __init__(self, tmp_path: Path) -> None:
        self.manifest, ranges = projected_ranges(tmp_path, [pdf("a.pdf", 4), pdf("b.pdf")], 2, failed={2})
        self.documents = PDFDocumentMergeStage(manifest_path=str(self.manifest)).process_batch(ranges)
        self.writer = page_output_writer(tmp_path / "output")
        self.files = [self.writer.process(document) for document in self.documents]
        self.paths = [task.data[0] for task in self.files]

    def validate(self, paths: list[str] | None = None, **options) -> dict:
        paths = self.paths if paths is None else paths
        return validation.validate_page_budget_outputs(
            str(self.manifest), paths, expected_output_version=TEST_OUTPUT_VERSION, **options
        )


@pytest.fixture
def pdfs(tmp_path: Path) -> WrittenPDFs:
    return WrittenPDFs(tmp_path)


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> WrittenPDFs:
    """Read-only Parquet and manifest outputs shared by the reader scenarios."""
    return WrittenPDFs(tmp_path_factory.mktemp("published-pdfs"))


ACCEPTED = {
    "coverage_passed": True,
    "documents": 2,
    "pages": 5,
    "successful_pages": 4,
    "failed_pages": 1,
    "all_pages_succeeded": False,
    "extraction_quality_validated": False,
    "output_version": TEST_OUTPUT_VERSION,
}


def copy(source: str, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    return str(shutil.copyfile(source, target))


@pytest.fixture(params=["calling_process", "ray_tasks"])
def reread(request: pytest.FixtureRequest) -> str:
    if request.param == "ray_tasks":
        request.getfixturevalue("shared_ray_client")
    return request.param


@pytest.mark.parametrize("empty", [False, True])
def test_completely_missing_documents_are_rejected(published: WrittenPDFs, empty: bool):
    with pytest.raises(ValueError, match="Missing whole PDFs"):
        published.validate([] if empty else published.paths[:1])


def test_replayed_writer_uses_same_filename_after_fanin_task_id_changes(pdfs: WrittenPDFs, tmp_path: Path):
    pdfs.documents[0].task_id = "random-fanin-task-id"
    assert pdfs.writer.process(pdfs.documents[0]).data == pdfs.files[0].data
    assert len(list((tmp_path / "output").glob("*.parquet"))) == 2


def test_swapped_source_version_is_not_accepted_as_same_document(pdfs: WrittenPDFs):
    records = [json.loads(line) for line in pdfs.manifest.read_text().splitlines()]
    records[0]["source_version"] = "new-bytes"
    pdfs.manifest.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Unexpected"):
        pdfs.validate()


def test_duplicate_delivered_documents_fail(published: WrittenPDFs):
    with pytest.raises(ValueError, match="Duplicate output paths"):
        published.validate(published.paths[:1] * 2)


def test_readback_resolves_configured_columns_from_the_original_record(pdfs: WrittenPDFs):
    records = [json.loads(line) for line in pdfs.manifest.read_text().splitlines()]
    for record in records:
        record["local_name"] = record["file_name"]
        record["file_name"] = record.pop("url")
    pdfs.manifest.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert pdfs.validate(file_name_field="local_name", url_field="file_name") == ACCEPTED


def test_persisted_page_omission_is_rejected_independently(pdfs: WrittenPDFs):
    document = pdfs.documents[0]
    with edit_page_rows(document, renumber=True) as (_, rows):
        rows[:] = [row for row in rows if row.get("page_number") != 1]
    pdfs.writer.process(document)
    with pytest.raises(ValueError, match="outcome"):
        pdfs.validate()


@pytest.mark.parametrize(
    ("use_documents", "error", "message"),
    [(False, ValueError, "Missing whole PDFs"), (True, TypeError, "FileGroupTask outputs from a writer")],
)
def test_driver_finalizer_requires_complete_writer_results(
    published: WrittenPDFs, use_documents: bool, error: type, message: str
):
    with pytest.raises(error, match=message):
        page_validator(published.manifest).process_batch(published.documents if use_documents else [])


@pytest.mark.parametrize("mixed", [False, True])
def test_wrong_or_mixed_output_version_is_rejected(pdfs: WrittenPDFs, mixed: bool):
    for document in pdfs.documents[:1] if mixed else pdfs.documents:
        with edit_page_rows(document) as (info, _):
            info["pdf_provenance"]["output_version"] = "0" * 64
        pdfs.writer.process(document)
    with pytest.raises(ValueError, match="expected_output_version"):
        pdfs.validate()


@pytest.mark.parametrize("entry", ["validator", "stage", "streaming-stage"])
def test_writer_and_reader_roundtrip_preserves_lineage_failures_and_reader_choice(
    pdfs: WrittenPDFs, monkeypatch: pytest.MonkeyPatch, entry: str
):
    reader = Mock(wraps=pq.read_table)
    monkeypatch.setattr(validation.pq, "read_table", reader)
    if entry == "validator":
        monkeypatch.setattr(validation.ray, "is_initialized", Mock(side_effect=AssertionError("Ray queried")))
        assert pdfs.validate() == ACCEPTED
    else:
        stage = page_validator(pdfs.manifest, stream_page_tasks=entry == "streaming-stage")
        result = stage.process_batch(pdfs.files)
        assert all(task._metadata["pdf_page_budget_validation"] == ACCEPTED for task in result)
    assert [call.args[0] for call in reader.call_args_list] == ([] if entry == "streaming-stage" else pdfs.paths)


@pytest.mark.parametrize("layout", ["file_uri", "hive_segment", "directory"])
def test_other_layouts_stay_with_the_dataset_reader(
    published: WrittenPDFs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
):
    paths = published.paths
    if layout == "file_uri":
        paths = [Path(path).as_uri() for path in paths]
    elif layout == "hive_segment":
        paths = [copy(path, tmp_path / "run=1" / Path(path).name) for path in paths]
    else:
        paths = [
            str(Path(copy(path, tmp_path / str(index) / "part.parquet")).parent) for index, path in enumerate(paths)
        ]
    monkeypatch.setattr(validation.pq, "ParquetFile", Mock(side_effect=AssertionError("direct reader used")))
    assert published.validate(paths, stream_page_tasks=True) == ACCEPTED


FAULTS = {
    "extra document": (ValueError, "Unexpected or duplicate delivered PDF"),
    "same document at another path": (ValueError, "Unexpected or duplicate delivered PDF"),
    "repeated page outcome": (ValueError, "Invalid page outcomes"),
    "file absent from disk": (FileNotFoundError, r"absent\.parquet"),
    "truncated file": (pa.ArrowInvalid, r"truncated\.parquet.*Parquet magic bytes not found"),
    "truncated before unexpected": (pa.ArrowInvalid, "Parquet magic bytes not found"),
    "unexpected before truncated": (ValueError, "Unexpected or duplicate delivered PDF"),
    "missing required column": (pa.ArrowInvalid, r"No match for FieldRef\.Name\(materialize_error\)"),
    "hive segment named like a file column": (pa.ArrowTypeError, "sample_id"),
}


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("stream_page_tasks", [False, True])
def test_faults_keep_the_error_of_the_dataset_reader_loop(
    published: WrittenPDFs, tmp_path: Path, fault: str, stream_page_tasks: bool
):
    # Only this fault rewrites a document in the original writer output.
    pdfs = WrittenPDFs(tmp_path) if fault == "repeated page outcome" else published
    first, second = pdfs.paths
    paths, max_pdfs = [first, second], None
    if fault == "extra document":
        max_pdfs = 1
    elif fault == "same document at another path":
        paths.append(copy(first, tmp_path / "copy.parquet"))
    elif fault == "repeated page outcome":
        with edit_page_rows(pdfs.documents[0]) as (info, _):
            info["page_outcomes"][1] = info["page_outcomes"][0]
        pdfs.writer.process(pdfs.documents[0])
    elif fault == "file absent from disk":
        paths[1] = str(tmp_path / "absent.parquet")
    elif fault in {"truncated file", "truncated before unexpected", "unexpected before truncated"}:
        truncated = tmp_path / "truncated.parquet"
        truncated.write_bytes(b"PAR1truncated")
        paths[1] = str(truncated)
        if fault != "truncated file":
            max_pdfs = 1
            paths = [str(truncated), second] if fault == "truncated before unexpected" else [second, str(truncated)]
    elif fault == "missing required column":
        paths[0] = str(tmp_path / "narrow.parquet")
        pq.write_table(pq.read_table(first).drop(["materialize_error"]), paths[0])
    else:
        paths[0] = copy(first, tmp_path / "sample_id=other" / "document.parquet")
    error_type, message = FAULTS[fault]
    with pytest.raises(error_type, match=message) as raised:
        pdfs.validate(paths, max_pdfs=max_pdfs, stream_page_tasks=stream_page_tasks)
    assert type(raised.value) is error_type


@pytest.fixture
def ready_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation.ray, "available_resources", lambda: {"CPU": 2})
    get = validation.ray.get
    # Wait for the real worker result before exercising ready receipt handling.
    monkeypatch.setattr(validation.ray, "get", lambda reference, **_: get(reference, timeout=60))


@pytest.fixture
def driver_reads():
    with patch.object(validation, "_file_receipt", wraps=validation._file_receipt) as reader:
        yield reader


@pytest.mark.usefixtures("ready_workers")
def test_ray_tasks_reread_ready_shares(published: WrittenPDFs, driver_reads: Mock, reread: str):
    assert published.validate(stream_page_tasks=True) == ACCEPTED
    expected = published.paths[:1] if reread == "ray_tasks" else published.paths
    assert driver_reads.call_args_list == list(map(call, expected))


@pytest.mark.parametrize("relative_paths", [False, True], ids=["no-cpus", "relative-paths"])
def test_files_ineligible_for_ray_are_read_by_the_driver(
    published: WrittenPDFs, monkeypatch: pytest.MonkeyPatch, relative_paths: bool
):
    paths = published.paths
    monkeypatch.setattr(validation.ray, "is_initialized", lambda: True)
    if relative_paths:
        monkeypatch.chdir(published.manifest.parent)
        paths = [str(Path(path).relative_to(published.manifest.parent)) for path in paths]
    else:
        monkeypatch.setattr(validation.ray, "available_resources", dict)
    monkeypatch.setattr(validation._ReceiptReader, "options", Mock(side_effect=AssertionError("task submitted")))
    assert published.validate(paths, stream_page_tasks=True) == ACCEPTED


def test_driver_takes_over_a_pending_share(
    published: WrittenPDFs, driver_reads: Mock, monkeypatch: pytest.MonkeyPatch, reread: str
):
    monkeypatch.setattr(validation.ray, "available_resources", lambda: {"CPU": 2})
    monkeypatch.setattr(validation.ray, "get", Mock(side_effect=validation.ray.exceptions.GetTimeoutError()))
    assert published.validate(stream_page_tasks=True) == ACCEPTED
    assert driver_reads.call_args_list == list(map(call, published.paths))
    if reread == "ray_tasks":
        validation.ray.get.assert_called_once()
        assert validation.ray.get.call_args.kwargs["timeout"] == 0


@pytest.fixture
def worker_share(shared_ray_client: None, monkeypatch: pytest.MonkeyPatch) -> Mock:  # noqa: ARG001
    monkeypatch.setattr(validation.ray, "available_resources", Mock(return_value={"CPU": 2}))
    worker = Mock()
    worker.remote.return_value = validation.ray.put([None])
    factory = Mock()
    factory.remote.return_value.read = worker
    monkeypatch.setattr(validation._ReceiptReader, "options", Mock(return_value=factory))
    monkeypatch.setattr(validation.ray, "kill", Mock())
    monkeypatch.setattr(validation.ray, "get", Mock(wraps=validation.ray.get))
    return worker


@pytest.mark.parametrize("failed_step", ["resources", "submission", "worker_read"])
def test_unavailable_ray_read_uses_driver_files(
    published: WrittenPDFs, driver_reads: Mock, failed_step: str, worker_share: Mock
):
    if failed_step == "resources":
        validation.ray.available_resources.side_effect = validation.RayError("unavailable")
    elif failed_step == "submission":
        worker_share.remote.side_effect = validation.RayError("unavailable")
        driver_reads.attach_mock(validation.ray.kill, "kill")

    assert published.validate(stream_page_tasks=True) == ACCEPTED
    assert driver_reads.call_args_list == list(map(call, published.paths))
    assert validation.ray.get.call_count == (1 if failed_step == "worker_read" else 0)
    if failed_step == "submission":
        assert driver_reads.mock_calls == [call.kill(ANY), *map(call, published.paths)]


@pytest.mark.parametrize("change", ["removed", "replaced", "mtime"])
def test_driver_rechecks_ready_worker_file_identity(
    pdfs: WrittenPDFs, tmp_path: Path, driver_reads: Mock, change: str, worker_share: Mock
):
    first, second = map(Path, pdfs.paths)
    receipt = validation._local_receipt(str(second))
    assert receipt is not None
    worker_share.remote.return_value = validation.ray.put([receipt])
    if change == "removed":
        second.unlink()
        expectation = pytest.raises(FileNotFoundError, match=second.stem)
    elif change == "replaced":
        replacement = tmp_path / "replacement.parquet"
        shutil.copyfile(first, replacement)
        replacement.replace(second)
        expectation = pytest.raises(ValueError, match="Unexpected or duplicate delivered PDF")
    else:
        old = second.stat()
        os.utime(second, ns=(old.st_atime_ns, old.st_mtime_ns + 1))
        expectation = nullcontext()
    with expectation:
        assert pdfs.validate(stream_page_tasks=True) == ACCEPTED
    assert driver_reads.call_args_list == list(map(call, pdfs.paths))
    validation.ray.get.assert_called_once()


@pytest.mark.usefixtures("shared_ray_client", "ready_workers")
def test_multi_file_share_keeps_the_first_file_error(published: WrittenPDFs, tmp_path: Path):
    missing = tmp_path / "missing.parquet"
    truncated = tmp_path / "truncated.parquet"
    truncated.write_bytes(b"PAR1truncated")
    paths = [*published.paths, str(missing), str(truncated)]
    with pytest.raises(FileNotFoundError, match=r"missing\.parquet") as error:
        published.validate(paths, stream_page_tasks=True)
    assert type(error.value) is FileNotFoundError


def test_stream_page_tasks_requires_a_boolean():
    with pytest.raises(TypeError, match="stream_page_tasks must be a boolean"):
        validation.validate_page_budget_outputs(
            "unused.jsonl", [], expected_output_version=TEST_OUTPUT_VERSION, stream_page_tasks="false"
        )


@pytest.mark.parametrize("value", ["", "not-a-version", "z" * 64])
def test_invalid_finalizer_contract_is_rejected_at_construction(value: str):
    with pytest.raises(ValueError, match="expected_output_version"):
        PDFPageBudgetValidationStage(manifest_path="unused.jsonl", expected_output_version=value)
