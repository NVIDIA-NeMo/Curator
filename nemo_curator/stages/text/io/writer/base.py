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

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fsspec.core import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask
from nemo_curator.utils.client_utils import is_remote_url
from nemo_curator.utils.file_utils import check_output_mode
from nemo_curator.utils.hash_utils import get_deterministic_hash


@dataclass
class BaseWriter(ProcessingStage[DocumentBatch, FileGroupTask], ABC):
    """Base class for all writer stages.

    This abstract base class provides common functionality for writing DocumentBatch
    tasks to files, including file naming, metadata handling, and filesystem operations.
    """

    path: str
    file_extension: str
    write_kwargs: dict[str, Any] = field(default_factory=dict)
    fields: list[str] | None = None
    name: str = "BaseWriter"
    mode: Literal["ignore", "overwrite", "append", "error"] = "ignore"
    append_mode_implemented: bool = False

    def __post_init__(self):
        # Resolve the filesystem and validate the mode, but defer filesystem
        # mutations until Pipeline.run knows whether this is a checkpoint resume.
        self.storage_options = (self.write_kwargs or {}).get("storage_options", {})
        self.fs, self._fs_path = url_to_fs(self.path, **self.storage_options)
        check_output_mode(
            self.mode,
            self.fs,
            self._fs_path,
            append_mode_implemented=self.append_mode_implemented,
            validate_only=True,
        )
        self._output_mode_prepared = False

    def _validate_pipeline_run(self, *, checkpoint_path: Path | None) -> None:
        """Validate this writer before any pipeline writer mutates its output."""
        if self._output_mode_prepared:
            return

        if checkpoint_path is not None and self.mode.strip().lower() == "overwrite":
            # Checkpoint state is local even when writer outputs may use a remote
            # filesystem. An overwrite of a local output directory must never
            # encompass the checkpoint directory, because Pipeline.run may create
            # Slurm run metadata there before writer preparation.
            if isinstance(self.fs, LocalFileSystem):
                output_path = Path(self._fs_path).resolve()
                resolved_checkpoint_path = checkpoint_path.resolve()
                try:
                    resolved_checkpoint_path.relative_to(output_path)
                except ValueError:
                    pass
                else:
                    msg = (
                        f"Cannot use mode='overwrite' for writer '{self.name}' because "
                        f"checkpoint_path={str(checkpoint_path)!r} is inside writer output "
                        f"path={str(output_path)!r}. Overwrite would delete checkpoint "
                        "metadata (including Slurm array run settings). Keep checkpoint_path "
                        "outside the writer output directory or use mode='ignore'."
                    )
                    raise ValueError(msg)

            from nemo_curator.utils.resumability_actor import METADATA_DIRNAME

            metadata_dir = checkpoint_path / METADATA_DIRNAME
            if metadata_dir.is_dir() and any(metadata_dir.glob("*.mdb")):
                msg = (
                    f"Cannot use mode='overwrite' for writer '{self.name}' while resuming from "
                    f"checkpoint_path={str(checkpoint_path)!r}: checkpoint metadata already exists, "
                    "so completed source partitions may be skipped after the output is cleared. "
                    "Use mode='ignore' to preserve existing output, or use a fresh checkpoint_path "
                    "and output path to start a new run."
                )
                raise ValueError(msg)

        # Re-check state at run time: for example, an output directory may have
        # appeared after a writer with mode="error" was constructed.
        check_output_mode(
            self.mode,
            self.fs,
            self._fs_path,
            append_mode_implemented=self.append_mode_implemented,
            validate_only=True,
        )

    def _prepare_pipeline_run(self) -> None:
        """Apply the configured output mode once the pipeline has passed preflight."""
        if self._output_mode_prepared:
            return
        check_output_mode(self.mode, self.fs, self._fs_path, append_mode_implemented=self.append_mode_implemented)
        self._output_mode_prepared = True

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def get_file_extension(self) -> str:
        """Return the file extension for this writer format."""
        return self.file_extension

    @abstractmethod
    def write_data(self, task: DocumentBatch, file_path: str) -> None:
        """Write data to file using format-specific implementation."""

    def process(self, task: DocumentBatch) -> FileGroupTask:
        """Process a DocumentBatch and write to files.

        Args:
            task (DocumentBatch): DocumentBatch containing data to write

        Returns:
            FileGroupTask: Task containing paths to written files
        """
        # Direct stage use (outside Pipeline.run) still applies the output mode
        # before the first write. Pipeline runs prepare the writer on the driver.
        if not self._output_mode_prepared:
            self._prepare_pipeline_run()

        # Get source files from metadata for deterministic naming
        if source_files := task._metadata.get("source_files"):
            filename = get_deterministic_hash(source_files, task.task_id)
        else:
            logger.warning("The task does not have source_files in metadata, using UUID for base filename")
            filename = uuid.uuid4().hex

        # Generate filename with appropriate extension using normalized fs path
        file_extension = self.get_file_extension()
        file_path = self.fs.sep.join([self._fs_path, f"{filename}.{file_extension}"])

        # For remote URLs, restore the protocol prefix so downstream code can infer the filesystem
        file_path_with_protocol = self.fs.unstrip_protocol(file_path) if is_remote_url(self.path) else file_path

        if self.fs.exists(file_path):
            logger.debug(f"File {file_path_with_protocol} already exists, overwriting it")

        self.write_data(task, file_path_with_protocol)
        logger.debug(f"Written {task.num_items} records to {file_path_with_protocol}")

        # Create FileGroupTask with written files using the full protocol-prefixed path
        return FileGroupTask(
            dataset_name=task.dataset_name,
            data=[file_path_with_protocol],
            _metadata={
                **task._metadata,
                "format": self.get_file_extension(),
            },
            _stage_perf=task._stage_perf,
        )
