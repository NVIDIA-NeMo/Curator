# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from ray import cloudpickle
from ray.data import ActorPoolStrategy, Dataset

from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._render_ahead import PDFRenderAheadAdapter
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.resources import Resources


@pytest.fixture
def stage() -> EarlyAdmissionStage:
    parser = NemotronParseHTTPClientStage(endpoint="http://localhost:8000/v1", model_name="served")
    return EarlyAdmissionStage(PDFPreprocessStage(), parser, stream_page_tasks=True)


@pytest.mark.parametrize("in_flight", [None, 3])
def test_fixed_pool_renders_one_parent_ahead_and_preserves_worker_options(
    stage: EarlyAdmissionStage, in_flight: int | None
) -> None:
    env = {"env_vars": {"EXAMPLE": "1"}}
    stage = stage.with_(num_workers=16, resources=Resources(cpus=3), runtime_env=env)
    dataset = Mock(spec=Dataset)
    dataset.context.max_tasks_in_flight_per_actor = in_flight
    PDFRenderAheadAdapter(stage).process_dataset(dataset)
    (actor_type,) = dataset.map_batches.call_args.args

    assert cloudpickle.loads(cloudpickle.dumps(actor_type)).__name__ == "EarlyAdmissionStageActor"
    assert dataset.map_batches.call_args.kwargs == {
        "batch_size": 1,
        "compute": ActorPoolStrategy(
            size=16, max_tasks_in_flight_per_actor=in_flight or 2, enable_true_multi_threading=True
        ),
        "max_concurrency": 2,
        "num_cpus": 3,
        "runtime_env": env,
    }


def test_autoscaling_pool_retains_rays_in_flight_limit(stage: EarlyAdmissionStage) -> None:
    stage = stage.with_(ray_stage_spec={"min_workers": 2, "max_workers": 8, "initial_workers": 4})
    dataset = Mock(spec=Dataset)
    PDFRenderAheadAdapter(stage).process_dataset(dataset)
    options = dataset.map_batches.call_args.kwargs

    assert options["max_concurrency"] == 2
    assert options["compute"] == ActorPoolStrategy(
        min_size=2, max_size=8, initial_size=4, enable_true_multi_threading=True
    )


@pytest.mark.parametrize(
    ("spec", "message"),
    [({"is_actor_stage": False}, "actor stage"), ({"ray_remote_args": {"max_concurrency": 3}}, "max_concurrency")],
)
def test_incompatible_worker_settings_fail_before_submission(
    stage: EarlyAdmissionStage, spec: dict, message: str
) -> None:
    dataset = Mock(spec=Dataset)
    with pytest.raises(ValueError, match=message):
        PDFRenderAheadAdapter(stage.with_(ray_stage_spec=spec)).process_dataset(dataset)
    dataset.map_batches.assert_not_called()
