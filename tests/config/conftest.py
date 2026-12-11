# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest


@pytest.fixture
def page_task_flags(tmp_path: Path) -> list[str]:
    """Supply the extraction contract used by the Parse CLI tests."""
    from tests.stages.interleaved.pdf.nemotron_parse.utils import TEST_EXTRACTION_CONFIG

    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(TEST_EXTRACTION_CONFIG))
    return ["--pages-per-task", "64", "--page-budget-extraction-config", str(contract)]
