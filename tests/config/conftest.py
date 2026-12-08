# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest


@pytest.fixture
def page_task_flags(tmp_path: Path) -> list[str]:
    """Supply the extraction contract used by the Parse CLI tests."""
    from tests.stages.interleaved.pdf.nemotron_parse.utils import TEST_EXTRACTION_CONFIG
    from tests.utils.nemotron_parse_pdf_helpers import cli_options

    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(TEST_EXTRACTION_CONFIG))
    return cli_options(pages_per_task=64, page_budget_extraction_config=contract)
