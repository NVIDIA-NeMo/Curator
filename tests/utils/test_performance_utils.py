# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
from copy import deepcopy

import pytest

from nemo_curator.utils.performance_utils import StagePerfStats

_MEASUREMENTS = {
    "process_time": 1.0,
    "actor_idle_time": 2.0,
    "input_data_size_mb": 3.0,
    "num_items_processed": 4,
}
_LEGACY_STATE = {"stage_name": "stage", **_MEASUREMENTS, "custom_metrics": {"pages": 5.0}}


def test_measurement_identity_preserves_public_metric_contract():
    stats = StagePerfStats("stage", 1.0, 2.0, 3.0, 4, {"pages": 5.0})
    assert stats.to_dict() == _LEGACY_STATE
    assert dict(stats.items()) == {**_MEASUREMENTS, "custom.pages": 5.0}
    assert stats == StagePerfStats(**deepcopy(_LEGACY_STATE))
    snapshot = pickle.loads(pickle.dumps(stats))  # noqa: S301 - trusted in-memory fixture
    stats.reset()
    assert stats._measurement_id != snapshot._measurement_id
    assert stats.process_time == 0.0
    assert snapshot.to_dict() == _LEGACY_STATE


def test_adding_stats_creates_one_new_measurement():
    first, second = StagePerfStats("stage", 1.0), StagePerfStats("stage", 2.0)
    total = first + second
    assert total.process_time == 3.0
    assert total._measurement_id not in {first._measurement_id, second._measurement_id}


@pytest.mark.parametrize("tuple_state", [False, True])
def test_legacy_stats_can_be_serialized_again_after_upgrade(*, tuple_state: bool) -> None:
    restored = StagePerfStats.__new__(StagePerfStats)
    legacy = deepcopy(_LEGACY_STATE)
    restored.__setstate__(tuple(legacy.values()) if tuple_state else legacy)

    copies = [pickle.loads(pickle.dumps(restored)) for _ in range(2)]  # noqa: S301 - trusted in-memory fixture

    assert all(copy.to_dict() == _LEGACY_STATE for copy in copies)
    assert copies[0]._measurement_id == copies[1]._measurement_id == restored._measurement_id
    assert restored._measurement_id != StagePerfStats("stage")._measurement_id
    assert not hasattr(restored, "unrelated_attribute")
