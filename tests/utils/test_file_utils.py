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

from __future__ import annotations

import io
import os
import tarfile
from typing import TYPE_CHECKING

import fsspec
import pytest

from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.utils.file_utils import (
    get_all_file_paths_and_size_under,
    get_all_file_paths_under,
    infer_dataset_name_from_path,
    parse_bytes_string_to_int,
    read_json_file,
    tar_safe_extract,
    write_json_file,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestJsonFiles:
    def test_local_file(self, tmp_path: Path):
        path = tmp_path / "nested" / "record.json"
        fs = fsspec.filesystem("file")

        write_json_file(str(path), {"b": 2, "a": 1}, fs)

        assert path.read_text() == '{"a": 1, "b": 2}\n'
        assert read_json_file(str(path), fs) == {"a": 1, "b": 2}

    def test_fsspec_file(self, tmp_path: Path):
        path = f"/{tmp_path.name}/nested/record.json"
        fs = fsspec.filesystem("memory")

        write_json_file(path, {"value": 1}, fs)

        assert read_json_file(path, fs) == {"value": 1}


class TestInferDatasetNameFromPath:
    """Test cases for infer_dataset_name_from_path function."""

    def test_local_paths(self):
        """Test local path dataset name inference."""
        assert infer_dataset_name_from_path("/home/user/my_dataset/file.txt") == "my_dataset"
        assert infer_dataset_name_from_path("./file.txt") == "file"
        assert infer_dataset_name_from_path("file.txt") == "file"

    def test_cloud_paths(self):
        """Test cloud storage path dataset name inference."""
        assert infer_dataset_name_from_path("s3://bucket/datasets/my_dataset/") == "my_dataset"
        assert infer_dataset_name_from_path("s3://bucket/datasets/my_dataset/data.parquet") == "data.parquet"
        assert infer_dataset_name_from_path("s3://my-bucket") == "my-bucket"
        assert infer_dataset_name_from_path("abfs://container@account.dfs.core.windows.net/dataset") == "dataset"

    def test_directory_paths(self):
        """Test local and cloud directory dataset name inference."""
        assert infer_dataset_name_from_path("/home/user/MyDataSet/", path_kind="directory") == "mydataset"
        assert infer_dataset_name_from_path("s3://bucket/MyDataSet/", path_kind="directory") == "mydataset"

    def test_case_conversion(self):
        """Test that results are converted to lowercase."""
        assert infer_dataset_name_from_path("s3://bucket/MyDataSet") == "mydataset"
        assert infer_dataset_name_from_path("/home/user/MyDataSet/file.txt") == "mydataset"


def _write_test_file(path: Path, content: str = "test", size_bytes: int | None = None) -> None:
    """Helper to create test files with specific content or size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if size_bytes is not None:
        path.write_bytes(b"x" * size_bytes)
    else:
        path.write_text(content)


class TestGetAllFilePathsUnder:
    """Test cases for get_all_file_paths_under function."""

    def test_recursion_with_filtering(self, tmp_path: Path):
        """Test recursive directory traversal with extension filtering."""
        # Create directory structure with mixed file types
        root = tmp_path / "data"
        files_to_create = [
            (root / "file1.jsonl", "{}"),
            (root / "file2.json", "{}"),
            (root / "file3.parquet", "{}"),
            (root / "file4.txt", "text"),
            (root / "subdir" / "file5.jsonl", "{}"),
            (root / "subdir" / "nested" / "file6.json", "{}"),
            (root / "subdir" / "file7.txt", "text"),
        ]

        for file_path, content in files_to_create:
            _write_test_file(file_path, content)

        # Test with recursion and filtering
        result = get_all_file_paths_under(
            str(root),
            recurse_subdirectories=True,
            keep_extensions=[".jsonl", ".json"],
        )

        expected_files = [
            str(root / "file1.jsonl"),
            str(root / "file2.json"),
            str(root / "subdir" / "file5.jsonl"),
            str(root / "subdir" / "nested" / "file6.json"),
        ]
        assert sorted(result) == sorted(expected_files)

    def test_no_recursion(self, tmp_path: Path):
        """Test directory traversal without recursion."""
        root = tmp_path / "data"
        files_to_create = [
            (root / "file1.jsonl", "{}"),
            (root / "file2.txt", "text"),
            (root / "subdir" / "file3.jsonl", "{}"),
        ]

        for file_path, content in files_to_create:
            _write_test_file(file_path, content)

        result = get_all_file_paths_under(
            str(root),
            recurse_subdirectories=False,
            keep_extensions=[".jsonl"],
        )

        # Should only include top-level jsonl files
        assert result == [str(root / "file1.jsonl")]

    def test_single_file_input(self, tmp_path: Path):
        """Test with a single file as input."""
        test_file = tmp_path / "single.jsonl"
        _write_test_file(test_file, "{}")

        result = get_all_file_paths_under(
            str(test_file),
            recurse_subdirectories=False,
            keep_extensions=[".jsonl"],
        )

        assert result == [str(test_file)]

    def test_no_extension_filtering(self, tmp_path: Path):
        """Test without extension filtering."""
        root = tmp_path / "data"
        files_to_create = [
            (root / "file1.jsonl", "{}"),
            (root / "file2.txt", "text"),
            (root / "file_no_ext", "content"),
        ]

        for file_path, content in files_to_create:
            _write_test_file(file_path, content)

        result = get_all_file_paths_under(
            str(root),
            recurse_subdirectories=False,
            keep_extensions=None,
        )

        expected_files = [str(f[0]) for f in files_to_create]
        assert sorted(result) == sorted(expected_files)

    @pytest.mark.parametrize(
        ("keep_extensions", "expected_names"),
        [
            ([".jsonl"], ["shard.jsonl"]),
            ([".jsonl.gz"], ["UPPER.JSONL.GZ", "shard.jsonl.gz"]),
            (["JSONL.GZ"], ["UPPER.JSONL.GZ", "shard.jsonl.gz"]),
            ([".warc.gz"], ["seg.warc.gz"]),
            ([".warc.wet.gz"], ["seg.warc.wet.gz"]),
            ([".tar", ".tar.gz", ".tgz"], ["shard.tar.gz", "shard.tgz"]),
            ([".gz"], ["UPPER.JSONL.GZ", "seg.warc.gz", "seg.warc.wet.gz", "shard.jsonl.gz", "shard.tar.gz"]),
            (["GZ"], ["UPPER.JSONL.GZ", "seg.warc.gz", "seg.warc.wet.gz", "shard.jsonl.gz", "shard.tar.gz"]),
            ([], []),
        ],
    )
    def test_multi_part_extension_filtering(
        self, tmp_path: Path, keep_extensions: list[str], expected_names: list[str]
    ):
        """Test that extensions match the end of the file name at a dot, ignoring case."""
        root = tmp_path / "data"
        names = [
            "shard.jsonl",
            "shard.jsonl.gz",
            "UPPER.JSONL.GZ",
            "seg.warc.gz",
            "seg.warc.wet.gz",
            "shard.tar.gz",
            "shard.tgz",
        ]
        for name in names:
            _write_test_file(root / name)

        result = get_all_file_paths_under(str(root), keep_extensions=keep_extensions)

        assert result == sorted(str(root / name) for name in expected_names)

    def test_empty_directory(self, tmp_path: Path):
        """Test with empty directory."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        result = get_all_file_paths_under(str(empty_dir))
        assert result == []


class TestGetAllFilePathsAndSizeUnder:
    """Test cases for get_all_file_paths_and_size_under function."""

    def test_files_with_sizes_sorted(self, tmp_path: Path):
        """Test that files are returned with sizes and sorted by size."""
        root = tmp_path / "sized_files"

        # Create files with different sizes
        files_with_sizes = [
            (root / "large.jsonl", 100),
            (root / "small.jsonl", 10),
            (root / "medium.jsonl", 50),
        ]

        for file_path, size in files_with_sizes:
            _write_test_file(file_path, size_bytes=size)

        result = get_all_file_paths_and_size_under(
            str(root),
            recurse_subdirectories=False,
            keep_extensions=[".jsonl"],
        )

        # Should be sorted by size (ascending)
        expected = [
            (str(root / "small.jsonl"), 10),
            (str(root / "medium.jsonl"), 50),
            (str(root / "large.jsonl"), 100),
        ]
        assert result == expected

    def test_files_with_paths_sorted(self, tmp_path: Path):
        """Test that files are returned with sizes and sorted by path."""
        root = tmp_path / "sized_files"

        # Create files with different sizes
        files_with_sizes = [
            (root / "large.jsonl", 100),
            (root / "small.jsonl", 10),
            (root / "medium.jsonl", 50),
        ]

        for file_path, size in files_with_sizes:
            _write_test_file(file_path, size_bytes=size)

        result = get_all_file_paths_and_size_under(
            str(root),
            recurse_subdirectories=False,
            keep_extensions=[".jsonl"],
            sort_by_size=False,
        )

        # Should be sorted by path (alphabetical)
        expected = [
            (str(root / "large.jsonl"), 100),
            (str(root / "medium.jsonl"), 50),
            (str(root / "small.jsonl"), 10),
        ]
        assert result == expected

    def test_with_recursion_and_filtering(self, tmp_path: Path):
        """Test recursive traversal with extension filtering and size info."""
        root = tmp_path / "nested_sized"

        files_to_create = [
            (root / "file1.jsonl", 20),
            (root / "file2.txt", 30),  # Should be filtered out
            (root / "subdir" / "file3.jsonl", 15),
            (root / "subdir" / "file4.parquet", 25),
        ]

        for file_path, size in files_to_create:
            _write_test_file(file_path, size_bytes=size)

        result = get_all_file_paths_and_size_under(
            str(root),
            recurse_subdirectories=True,
            keep_extensions=[".jsonl", ".parquet"],
        )

        expected = [
            (str(root / "subdir" / "file3.jsonl"), 15),
            (str(root / "file1.jsonl"), 20),
            (str(root / "subdir" / "file4.parquet"), 25),
        ]
        assert result == expected

    def test_single_file_with_size(self, tmp_path: Path):
        """Test single file input returns correct size."""
        test_file = tmp_path / "single.jsonl"
        _write_test_file(test_file, size_bytes=42)

        result = get_all_file_paths_and_size_under(str(test_file))
        assert result == [(str(test_file), 42)]

    def test_missing_path_lists_nothing(self, tmp_path: Path):
        """A path that does not exist, or lies below a file, is skipped."""
        test_file = tmp_path / "single.jsonl"
        _write_test_file(test_file)

        assert get_all_file_paths_and_size_under(str(tmp_path / "missing.jsonl")) == []
        assert get_all_file_paths_and_size_under(str(test_file / "below_a_file.jsonl")) == []

    @pytest.mark.skipif(os.geteuid() == 0, reason="root can read every path")
    def test_unreadable_path_raises(self, tmp_path: Path):
        """A path that cannot be looked up fails the listing instead of being dropped from it."""
        locked = tmp_path / "locked"
        _write_test_file(locked / "data.jsonl")
        locked.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                get_all_file_paths_and_size_under(str(locked / "data.jsonl"))
        finally:
            locked.chmod(0o755)


class TestFilePartitioningStageGetters:
    """Test cases for FilePartitioningStage private methods."""

    def test_get_file_list_with_sizes_directory_sort_by_size(self, tmp_path: Path):
        """Test _get_file_list_with_sizes with directory input."""
        root = tmp_path / "sized_stage_test"

        files_with_sizes = [
            (root / "large.jsonl", 80),
            (root / "small.json", 20),
            (root / "medium.parquet", 50),
            (root / "nested" / "tiny.jsonl", 5),
        ]

        for file_path, size in files_with_sizes:
            _write_test_file(file_path, size_bytes=size)

        stage = FilePartitioningStage(file_paths=str(root))
        # Default is to sort by size
        result = stage._get_file_list_with_sizes()

        # Should be sorted by size (ascending)
        expected = [
            (str(root / "nested" / "tiny.jsonl"), 5),
            (str(root / "small.json"), 20),
            (str(root / "medium.parquet"), 50),
            (str(root / "large.jsonl"), 80),
        ]
        assert result == expected

    def test_get_file_list_with_sizes_directory_sort_by_path(self, tmp_path: Path):
        """Test _get_file_list_with_sizes with directory input and sort_by_size=False."""
        root = tmp_path / "sized_stage_test"

        files_with_sizes = [
            (root / "large.jsonl", 80),
            (root / "small.json", 20),
            (root / "medium.parquet", 50),
            (root / "nested" / "tiny.jsonl", 5),
        ]

        for file_path, size in files_with_sizes:
            _write_test_file(file_path, size_bytes=size)

        stage = FilePartitioningStage(file_paths=str(root))
        result = stage._get_file_list_with_sizes(sort_by_size=False)

        # Should be sorted by path (alphabetical)
        expected = [
            (str(root / "large.jsonl"), 80),
            (str(root / "medium.parquet"), 50),
            (str(root / "nested" / "tiny.jsonl"), 5),
            (str(root / "small.json"), 20),
        ]
        assert result == expected

    def test_get_file_list_invalid_input(self):
        """Test that invalid input types raise TypeError."""
        stage = FilePartitioningStage(file_paths=123)  # Invalid type

        with pytest.raises(TypeError, match="Invalid file paths"):
            stage._get_file_list_with_sizes()

    def test_parse_bytes_string_to_int(self):
        """Test parse_bytes_string_to_int method."""
        assert parse_bytes_string_to_int("100B") == 100
        assert parse_bytes_string_to_int("1KB") == 1000
        assert parse_bytes_string_to_int("1KiB") == 1024
        assert parse_bytes_string_to_int("1MB") == 1000 * 1000
        assert parse_bytes_string_to_int("1MiB") == 1024 * 1024
        assert parse_bytes_string_to_int("1GB") == 1000 * 1000 * 1000
        assert parse_bytes_string_to_int("1GiB") == 1024 * 1024 * 1024
        assert parse_bytes_string_to_int("2TB") == 2 * 1000 * 1000 * 1000 * 1000
        assert parse_bytes_string_to_int("2TiB") == 2 * 1024 * 1024 * 1024 * 1024
        assert parse_bytes_string_to_int("100") == 100  # No unit defaults to bytes


class TestTarSafeExtract:
    @staticmethod
    def extract(tmp_path: Path, members: list[tarfile.TarInfo], errorlevel: int = 1) -> None:
        archive = tmp_path / "input.tar"
        with tarfile.open(archive, "w") as tar:
            for member in members:
                tar.addfile(member, io.BytesIO(b"x") if member.isfile() else None)
        with tarfile.open(archive, errorlevel=errorlevel) as tar:
            tar_safe_extract(tar, str(tmp_path / "root"))

    @staticmethod
    def member(name: str, kind: bytes = tarfile.REGTYPE, target: str = "") -> tarfile.TarInfo:
        member = tarfile.TarInfo(name)
        member.type = kind
        member.linkname = target
        member.size = 1 if member.isfile() else 0
        return member

    @pytest.mark.parametrize("errorlevel", [0, 1, 2])
    def test_chained_symlinks(self, tmp_path: Path, errorlevel: int) -> None:
        members = [self.member("a", tarfile.SYMTYPE, "."), self.member("a/b", tarfile.SYMTYPE, ".")]
        members.append(self.member("a/b/../outside"))
        # Patched tarfile versions may normalize the path instead of rejecting it.
        try:
            self.extract(tmp_path, members, errorlevel)
        except ValueError as exc:
            assert "outside" in str(exc)  # noqa: PT017
        else:
            assert (tmp_path / "root/outside").read_bytes() == b"x"
        assert not (tmp_path / "outside").exists()

    @pytest.mark.parametrize("directory_link", [True, False])
    def test_preexisting_symlink(self, tmp_path: Path, directory_link: bool) -> None:
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        if directory_link:
            outside.mkdir()
            (root / "link").symlink_to(outside, target_is_directory=True)
            name = "link/file"
        else:
            outside.write_text("unchanged")
            (root / "link").symlink_to(outside)
            name = "link"
        with pytest.raises(ValueError, match="outside"):
            self.extract(tmp_path, [self.member(name)])
        if directory_link:
            assert list(outside.iterdir()) == []
        else:
            assert outside.read_text() == "unchanged"

    @pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
    def test_link_escape(self, tmp_path: Path, kind: bytes) -> None:
        with pytest.raises(ValueError, match=r"outside|Symlink"):
            self.extract(tmp_path, [self.member("nested/link", kind, "../../outside")])
        assert not (tmp_path / "outside").exists()

    @pytest.mark.parametrize("kind", [tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.FIFOTYPE])
    def test_special_member(self, tmp_path: Path, kind: bytes) -> None:
        with pytest.raises(ValueError, match="Device"):
            self.extract(tmp_path, [self.member("special", kind)])
        assert not (tmp_path / "root/special").exists()

    def test_safe_files_and_links(self, tmp_path: Path) -> None:
        self.extract(
            tmp_path,
            [
                self.member("nested/file"),
                self.member("nested/link", tarfile.SYMTYPE, "file"),
                self.member("hardlink", tarfile.LNKTYPE, "nested/file"),
            ],
        )
        for name in ["nested/file", "nested/link", "hardlink"]:
            assert (tmp_path / "root" / name).read_bytes() == b"x"

    @pytest.mark.parametrize("capability", ["data_filter", "LinkFallbackError"])
    def test_missing_filter_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capability: str
    ) -> None:
        monkeypatch.delattr(tarfile, capability)
        with pytest.raises(RuntimeError, match=r"requires.*data_filter"):
            self.extract(tmp_path, [self.member("file")])
        assert not (tmp_path / "root").exists()

    def test_link_fallback_is_filtered(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def unavailable_symlink(*_args: object) -> None:
            raise OSError

        monkeypatch.setattr("os.symlink", unavailable_symlink)
        members = [self.member("link", tarfile.SYMTYPE, "target"), self.member("target", tarfile.FIFOTYPE)]
        with pytest.raises(ValueError, match="special file"):
            self.extract(tmp_path, members, errorlevel=0)
        assert not (tmp_path / "root/link").exists()
        assert not (tmp_path / "root/target").exists()
