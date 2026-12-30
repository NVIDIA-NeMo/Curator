#!/bin/bash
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

set -euo pipefail

CHECK_ONLY=0
PYTHON=${PYTHON:-python}
CURATOR_UNDER_TEST_REPO_DIR=${CURATOR_BENCHMARK_CURATOR_REPO_DIR:-/opt/Curator}

usage() {
    cat <<'EOF'
Usage: install_cv2.sh [--check]

Installs the Curator-under-test cv2 extra. Several image, PDF, and video
workflows require opencv-python-headless, but Curator keeps it out of the
default install because its wheel vendors FFmpeg.

Options:
  --check  Verify cv2 and semdedup's fsspec parquet API without installing.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

check_cv2_environment() {
    "$PYTHON" - <<'PY'
import sys

try:
    import cv2
except Exception as exc:
    print(f"ERROR: cv2 not importable: {exc}", file=sys.stderr)
    raise SystemExit(1)

try:
    import fsspec
    from fsspec.parquet import open_parquet_files  # noqa: F401
except Exception as exc:
    print(f"ERROR: fsspec parquet API not importable: {exc}", file=sys.stderr)
    raise SystemExit(1)

print(f"cv2 available: {cv2.__version__}")
print(f"fsspec parquet API available: {fsspec.__version__}")
PY
}

if check_cv2_environment; then
    exit 0
fi

if [ "$CHECK_ONLY" -eq 1 ]; then
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required to install cv2 dependencies." >&2
    exit 1
fi

if [ ! -d "$CURATOR_UNDER_TEST_REPO_DIR" ]; then
    echo "ERROR: Curator-under-test repo directory not found: $CURATOR_UNDER_TEST_REPO_DIR" >&2
    exit 1
fi

# Install only the extra's dependencies; preserve Curator and its native stack.
"$PYTHON" - "$CURATOR_UNDER_TEST_REPO_DIR" <<'PY'
import subprocess
import sys
import tempfile
import tomllib
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

project = tomllib.loads((Path(sys.argv[1]) / "pyproject.toml").read_text())
uv = project["tool"]["uv"]
constraints = list(uv["constraint-dependencies"])
# OpenCV must not upgrade NumPy underneath existing native extensions.
with suppress(PackageNotFoundError):
    constraints.append(f"numpy=={version('numpy')}")

requirements = list(project["project"]["optional-dependencies"]["cv2"])
repair_options = []
try:
    from fsspec.parquet import open_parquet_files  # noqa: F401
except ImportError:
    # Constraints alone do not request an upgrade of an incompatible installed FSSpec.
    print("Repairing missing FSSpec parquet API within Curator-under-test constraints.", file=sys.stderr)
    requirements.append("fsspec")
    repair_options = ["--upgrade-package", "fsspec"]

with tempfile.TemporaryDirectory() as directory:
    constraints_path = Path(directory) / "constraints.txt"
    constraints_path.write_text("\n".join(constraints) + "\n")
    overrides_path = Path(directory) / "overrides.txt"
    overrides_path.write_text("\n".join(uv["override-dependencies"]) + "\n")
    subprocess.run(
        [
            "uv", "--no-config", "pip", "install", "--no-sources", "--python", sys.executable,
            "--constraint", str(constraints_path), "--override", str(overrides_path),
            *repair_options, *requirements,
        ],
        check=True,
    )
PY

check_cv2_environment
