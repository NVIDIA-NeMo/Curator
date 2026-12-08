# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Validate opt-in served reader configuration."""

import json
import os
import time
from collections import Counter
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pyarrow.parquet as pq
import pytest
from PIL import Image

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MODEL_PATH
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_version
from nemo_curator.stages.interleaved.pdf.nemotron_parse.pipeline import build_pdf_pipeline
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask
from nemo_curator.tasks.utils import TaskPerfUtils
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    TEST_EXTRACTION_CONFIG,
    page_output_writer,
    page_reader,
    page_validator,
    reader_with_manifest,
    serve_colours,
    served_extraction_config,
    served_reader,
    write_manifest,
)

_positional_reader = partial(NemotronParsePDFReader, "input.jsonl", None, "pdfs", None, DEFAULT_MODEL_PATH, "vllm")
PNG_REUSE_MODE_ERROR = r"requires served Parse 3\.5 single mode"


def test_served_options_do_not_rebind_existing_positional_endpoint():
    reader = _positional_reader(
        10,
        None,
        300,
        50,
        4,
        64,
        8192,
        False,
        False,
        10,
        "pdf_dataset",
        "file_name",
        "cc_pdf_file_names",
        "url",
        "http://unused/v1",
        "served-model",
        8,
    )
    assert reader.inference_server_endpoint == "http://unused/v1"
    assert reader._inference.model_name == "served-model"
    assert reader._inference.num_workers() == 8
    assert reader.parse_mode == "single"


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"parse_mode": "single"}, ValueError, "requires inference_server_endpoint"),
        (
            {"parse_mode": "single", "inference_server_reuse_encoded_images": True},
            ValueError,
            "requires inference_server_endpoint",
        ),
        (
            {"inference_server_endpoint": "http://unused/v1", "inference_server_reuse_encoded_images": 1},
            TypeError,
            "must be a boolean",
        ),
    ],
)
def test_reader_rejects_invalid_serving_options_without_an_endpoint(options: dict, error: type, message: str):
    with pytest.raises(error, match=message):
        reader_with_manifest(**options)


def test_served_modes_keep_default_model_and_client_workers():
    reader = served_reader(parse_mode="triple", triple_regions="detector", inference_server_client_num_workers=8)
    assert reader.model_path == DEFAULT_MODEL_PATH
    assert reader._inference.model_name == DEFAULT_MODEL_PATH
    assert reader._inference.parse_mode == "triple"
    assert reader._inference.triple_regions == "detector"
    assert reader._preprocessor.retain_failures
    assert reader._inference.ray_stage_spec() == {"is_actor_stage": True}
    default = reader_with_manifest(inference_server_endpoint="http://unused/v1")
    assert default._inference.parse_mode == "single"
    assert default._preprocessor.retain_failures
    assert default._inference.ray_stage_spec() == {"is_actor_stage": True}


def test_encoded_image_reuse_wires_both_stages_without_changing_execution_controls():
    control = served_reader()
    candidate = served_reader(inference_server_reuse_encoded_images=True)
    assert not control._preprocessor.reuse_encoded_images
    assert not control._inference.reuse_encoded_images
    assert candidate._preprocessor.reuse_encoded_images
    assert candidate._inference.reuse_encoded_images
    assert candidate._inference.inference_batch_size == control._inference.inference_batch_size
    assert candidate._inference.num_workers() == control._inference.num_workers()


@pytest.mark.parametrize("mode", [None, "double", "triple"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"inference_server_reuse_encoded_images": True}, PNG_REUSE_MODE_ERROR),
        ({"pages_per_task": 64}, "single mode"),
    ],
    ids=["PNG reuse", "page budget"],
)
def test_served_options_require_single_mode(mode: str | None, options: dict, message: str):
    with pytest.raises(ValueError, match=message):
        served_reader(parse_mode=mode, **options)


def test_page_budget_keeps_http_capacity_and_adds_nonresumable_merge():
    reader = page_reader(inference_batch_size=64, inference_server_client_num_workers=36)
    assert reader._inference.inference_batch_size == 64
    assert reader._inference.num_workers() == 36
    assert reader._partitioner.pages_per_task == 64
    # Document grouping handles page chunks without an intermediate repartition.
    assert reader._postprocessor.ray_stage_spec() == {"is_fanout_stage": False}
    assert not reader.decompose()[-1].is_resumable


def test_whole_pdf_postprocessing_does_not_add_a_fanout_boundary():
    reader = served_reader()
    assert reader._postprocessor.ray_stage_spec() == {"is_fanout_stage": False}
    assert "run_on_driver" not in reader.decompose_and_apply_with()[0].ray_stage_spec()


def test_pdf_task_controls_do_not_change_page_mode_output_version(single_pdf_manifest: Path):
    versions = []
    for pdfs_per_task, max_pages in ((1, 1), (100, 500)):
        reader = page_reader(manifest_path=str(single_pdf_manifest), pdfs_per_task=pdfs_per_task, max_pages=max_pages)
        (task,) = reader.decompose()[0].process(EmptyTask())
        versions.append(output_version(task._metadata))
    assert versions[0] == versions[1]


def test_page_budget_rejects_the_default_executor_before_processing():
    pipeline = Pipeline(name="wrong_backend")
    pipeline.add_stage(page_reader(manifest_path="not-opened.jsonl"))
    with pytest.raises(TypeError, match="PDFPageExecutor"):
        pipeline.run()


def test_page_budget_does_not_rebind_positional_reader_arguments():
    reader = _positional_reader(8, 17, inference_server_endpoint="http://unused/v1")
    assert reader.max_pdfs == reader._partitioner.max_pdfs == 17
    assert reader.pdfs_per_task == 8
    assert reader.pages_per_task is None


def test_overlap_keeps_page_tasking_and_inference_worker_settings() -> None:
    config = {
        **TEST_EXTRACTION_CONFIG,
        "render": {**TEST_EXTRACTION_CONFIG["render"], "raster_max_size": [1024, 1024]},
    }
    reader = page_reader(
        page_budget_extraction_config=config,
        raster_max_size=(1024, 1024),
        persistent_rendering=True,
        overlap_rendering=True,
    )
    reader.with_(
        {
            reader._preprocessor.name: {"resources": Resources(cpus=3.0)},
            reader._inference.name: {"num_workers": 5, "batch_size": 2, "resources": Resources(cpus=2.0)},
        }
    )

    partitioner, overlap, postprocess, merge = reader.decompose_and_apply_with()

    assert partitioner is reader._partitioner
    assert postprocess is reader._postprocessor
    assert merge is reader._merger
    assert isinstance(overlap, EarlyAdmissionStage)
    assert overlap.ray_stage_spec()["is_actor_stage"]
    assert overlap.num_workers() == 5
    assert overlap.batch_size == 2
    assert overlap.resources.cpus == 5
    assert overlap.renderer.raster_max_size == (1024, 1024)
    assert overlap.renderer.persistent_rendering


def test_repetition_detection_reaches_the_http_stage_and_requires_page_mode() -> None:
    assert page_reader()._inference.repetition_detection is None
    reader = page_reader(inference_server_repetition_detection=(128, 200))
    assert reader._inference.repetition_detection == (128, 200)
    for unrecorded in (reader_with_manifest, served_reader):
        with pytest.raises(ValueError, match="Repetition detection requires served Parse"):
            unrecorded(inference_server_repetition_detection=(128, 200))


def test_custom_raster_cap_requires_matching_extraction_identity() -> None:
    with pytest.raises(ValueError, match="does not match rendering settings"):
        page_reader(raster_max_size=(1024, 1024))


@pytest.mark.usefixtures("shared_ray_client")
def test_real_ray_overlap_publishes_the_same_pages_as_separate_stages(
    tmp_path: Path,
    parse_package: ModuleType,
    http_endpoint: SimpleNamespace,
) -> None:
    pytest.importorskip("pypdfium2")
    pages = {"short.pdf": 3, "long.pdf": 9, "absent.pdf": 2, "refused.pdf": 4}
    # Every page is one solid colour, so a request and its answer name the page they belong to.
    cells = {
        (name, page): (index + 1, page % 6 + 1, page // 6 + 1)
        for index, (name, count) in enumerate(pages.items())
        for page in range(count)
    }
    failures = {
        ("absent.pdf", 0): "PDFError",
        ("absent.pdf", 1): "PDFError",
        ("refused.pdf", 2): "BadRequestError",
    }
    served = []

    def before_reply(cell: tuple[int, int, int]) -> None:
        served.append(cell)
        # A parent stays open long enough for the actor to render the task after it.
        time.sleep(0.3)

    serve_colours(http_endpoint, before_reply, refused=cells["refused.pdf", 2], step=32)
    for name, count in pages.items():
        if name != "absent.pdf":
            images = [
                Image.new("RGB", (200, 260), tuple(32 * value for value in cells[name, page])) for page in range(count)
            ]
            images[0].save(tmp_path / name, save_all=True, append_images=images[1:])
    manifest = write_manifest(tmp_path, [{"file_name": name, "num_pages": count} for name, count in pages.items()])
    config = served_extraction_config(parse_package)
    published, requests, rendered_ahead = {}, {}, {}
    streaming = {"overlap_rendering": True, "stream_page_tasks": True}
    for arm, options in {
        "separate": {},
        "overlap": {"overlap_rendering": True},
        "streaming": streaming,
        "streaming_persistent_reuse": {
            **streaming,
            "persistent_rendering": True,
            "inference_server_reuse_encoded_images": True,
        },
    }.items():
        start = len(http_endpoint.requests)
        reader = page_reader(
            manifest_path=str(manifest),
            pdf_dir=str(tmp_path),
            pages_per_task=4,
            page_budget_extraction_config=config,
            inference_server_endpoint=http_endpoint.endpoint,
            inference_server_model_name="served",
            inference_server_client_num_workers=1,
            **options,
        )
        # Ray workers import the parser package from the driver's path.
        overrides = {"runtime_env": {"env_vars": {"PYTHONPATH": os.environ.get("PYTHONPATH", "")}}}
        reader.with_({reader._inference.name: overrides})
        if arm == "streaming_persistent_reuse":
            pipeline = build_pdf_pipeline(reader, str(tmp_path / arm))
        else:
            pipeline = Pipeline(
                name=arm,
                stages=[
                    reader,
                    page_output_writer(tmp_path / arm),
                    page_validator(
                        manifest,
                        expected_output_version=output_version({"pdf_extraction_config": config}),
                        stream_page_tasks=reader.stream_page_tasks,
                    ),
                ],
            )
        tasks = pipeline.run(PDFPageExecutor())
        assert any(isinstance(stage, EarlyAdmissionStage) for stage in pipeline.stages) is bool(options)
        validation = tasks[0]._metadata["pdf_page_budget_validation"]
        assert (validation["documents"], validation["successful_pages"], validation["failed_pages"]) == (4, 15, 3)
        rows = [row for task in tasks for path in task.data for row in pq.read_table(path).to_pylist()]
        page_rows = {(row["pdf_name"], row["page_number"]): row for row in rows if row["page_number"] is not None}
        assert len(page_rows) == sum(row["page_number"] is not None for row in rows) == len(cells)
        for page, row in page_rows.items():
            if page in failures:
                assert json.loads(row["materialize_error"])["type"] == failures[page]
            else:
                assert not row["materialize_error"]
                assert "CELL-{}-{}-{}".format(*cells[page]) in row["text_content"]
        assert Counter(served[start:]) == Counter(cell for page, cell in cells.items() if page[0] != "absent.pdf")
        requests[arm] = Counter(http_endpoint.raw[start:])
        published[arm] = sorted(rows, key=lambda row: (row["pdf_name"], row["position"]))
        rendered_ahead[arm] = TaskPerfUtils.aggregate_task_metrics(tasks).get(
            f"{reader._inference.name}_custom.render_ahead_pages_sum"
        )
    request = http_endpoint.requests[0]
    assert request["model"] == "served"
    assert request["messages"][0]["content"][0]["text"] == parse_package.PROMPT
    for arm in ("overlap", "streaming", "streaming_persistent_reuse"):
        assert requests[arm] == requests["separate"]
        assert published[arm] == published["separate"]
    # Ray Data hands the actor its next task early only when the stage asks for it.
    assert rendered_ahead["separate"] is None
    assert not rendered_ahead["overlap"]
    assert min(rendered_ahead["streaming"], rendered_ahead["streaming_persistent_reuse"]) > 0


@pytest.mark.parametrize("override", [{"max_tokens": 17}, {"text_in_pic": True}])
def test_reader_rejects_unsupported_parser_overrides(override: dict):
    with pytest.raises(ValueError, match="model package"):
        served_reader(**override)


@pytest.mark.parametrize(
    "override",
    [
        {"num_workers": 1},
        {"num_workers_per_node": 1},
        {"batch_size": 7},
        {"batch_size": 1},
        {"ray_stage_spec": {"max_workers": 2}},
    ],
)
def test_overlap_rejects_conflicting_renderer_limits(override: dict):
    reader = page_reader(overlap_rendering=True)
    reader.with_({reader._preprocessor.name: override, reader._inference.name: {"batch_size": 2}})
    with pytest.raises(ValueError, match="compatible renderer"):
        reader.decompose_and_apply_with()
