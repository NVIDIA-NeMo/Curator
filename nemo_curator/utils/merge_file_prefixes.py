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

"""
Simplified version of the tools/merge_datasets.py script from the Megatron-LM library
(https://github.com/NVIDIA/Megatron-LM/blob/main/tools/merge_datasets.py).
"""

import argparse
import os
import shutil
import struct
from types import TracebackType

import numpy as np

_INDEX_HEADER = b"MMIDIDX\x00\x00"


def extract_index_contents(idx_path: str) -> tuple[np.ndarray, np.ndarray, type[np.number]]:
    """Extract the index contents from the index file

    Args:
        idx_path (str): The path to the index file

    Returns:
        Tuple[np.ndarray, np.ndarray, Type[np.number]]: The sequence lengths, document indices and dtype
                of the index file
    """
    with open(idx_path, "rb") as stream:
        header = stream.read(9)
        assert header == _INDEX_HEADER, f"bad header, cannot read: {idx_path}"  # noqa: S101

        version = struct.unpack("<Q", stream.read(8))[0]
        assert version == 1, f"bad version, cannot read: {idx_path}"  # noqa: S101

        code = struct.unpack("<B", stream.read(1))[0]
        dtype = np.int32 if code == 4 else np.uint16  # noqa: PLR2004

        sequence_count = struct.unpack("<Q", stream.read(8))[0]
        document_count = struct.unpack("<Q", stream.read(8))[0]

        offset = stream.tell()

    index_mmap = np.memmap(idx_path, mode="r", order="C")
    try:
        buffer = memoryview(index_mmap)
        sequence_lengths = np.frombuffer(buffer, dtype=np.int32, count=sequence_count, offset=offset).copy()
        documents_offset = offset + sequence_lengths.nbytes + sequence_count * np.dtype(np.int64).itemsize
        document_indices = np.frombuffer(buffer, dtype=np.int64, count=document_count, offset=documents_offset).copy()
        del buffer
    finally:
        index_mmap._mmap.close()

    return sequence_lengths, document_indices, dtype


class _IndexWriter:
    """Simplified version of the _IndexWriter class from the Megatron-LM library.

    Object class to write the index (.idx) file

    Args:
        idx_path (str): The path to the index file

        dtype (Type[np.number]): The dtype of the index file
    """

    def __init__(self, idx_path: str, dtype: type[np.number]) -> None:
        self.idx_path = idx_path
        self.dtype = dtype

    def __enter__(self) -> "_IndexWriter":
        """Enter the context introduced by the 'with' keyword

        Returns:
            _IndexWriter: The instance
        """
        self.idx_writer = open(self.idx_path, "wb")
        # fixed, vestigial practice
        self.idx_writer.write(_INDEX_HEADER)
        # fixed, vestigial practice
        self.idx_writer.write(struct.pack("<Q", 1))
        # the numeric code for the dtype
        self.idx_writer.write(struct.pack("<B", 4 if self.dtype == np.int32 else 8))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit the context introduced by the 'with' keyword

        Args:
            exc_type (Optional[Type[BaseException]]): Exception type

            exc_val (Optional[BaseException]): Exception value

            exc_tb (Optional[TracebackType]): Exception traceback object

        Returns:
            Optional[bool]: Whether to silence the exception
        """
        self.idx_writer.close()
        return None

    def write(
        self,
        sequence_lengths: np.ndarray,
        document_indices: np.ndarray,
    ) -> None:
        """Write the index (.idx) file

        Args:
            sequence_lengths (List[int]): The length of each sequence

            document_indices (np.ndarray): The sequence indices demarcating the end of each document
        """
        # the number of sequences in the dataset
        sequence_count = len(sequence_lengths)
        self.idx_writer.write(struct.pack("<Q", sequence_count))

        # the number of documents in the dataset
        document_count = len(document_indices)
        self.idx_writer.write(struct.pack("<Q", document_count))

        # the number of tokens per sequence
        self.idx_writer.write(sequence_lengths.astype(np.int32, copy=False).tobytes(order="C"))
        lengths = np.asarray(sequence_lengths, dtype=np.int64)
        itemsize = 4 if self.dtype == np.int32 else 2
        pointers = (np.cumsum(lengths, dtype=np.int64) - lengths) * itemsize
        self.idx_writer.write(pointers.tobytes(order="C"))
        self.idx_writer.write(document_indices.astype(np.int64, copy=False).tobytes(order="C"))


class IndexedDatasetBuilder:
    """Simplified version of the IndexedDatasetBuilder class from the Megatron-LM library.

    Builder class for the IndexedDataset class

    Args:
        bin_path (str): The path to the data (.bin) file

        dtype (Type[np.number], optional): The dtype of the index file. Defaults to np.int32.

    """

    def __init__(self, bin_path: str, dtype: type[np.number]) -> None:
        self.data_file = open(bin_path, "wb")  # noqa: SIM115
        self.dtype = dtype

        self.sequence_lengths: list[np.ndarray] = []
        self.document_indices: list[tuple[np.ndarray, int]] = []
        self.sequence_count = 0

    def add_index(self, path_prefix: str) -> None:
        """Add an entire IndexedDataset to the dataset

        Args:
            path_prefix (str): The index (.idx) and data (.bin) prefix
        """
        # Concatenate index
        sequence_lengths, document_indices, dtype = extract_index_contents(path_prefix + ".idx")
        assert dtype == self.dtype  # noqa: S101

        offset = self.sequence_count
        self.sequence_lengths.append(sequence_lengths)
        self.document_indices.append((document_indices[1:], offset))
        self.sequence_count += len(sequence_lengths)

        # Concatenate data
        with open(path_prefix + ".bin", "rb") as f:
            shutil.copyfileobj(f, self.data_file, length=8 * 1024 * 1024)

    def finalize(self, idx_path: str) -> None:
        """Clean up and write the index (.idx) file

        Args:
            idx_path (str): The path to the index file
        """
        self.data_file.close()
        with _IndexWriter(idx_path, self.dtype) as writer:
            sequence_count = self.sequence_count
            document_count = 1 + sum(len(indices) for indices, _ in self.document_indices)
            writer.idx_writer.write(struct.pack("<Q", sequence_count))
            writer.idx_writer.write(struct.pack("<Q", document_count))

            chunk_size = 1_000_000
            for prefix_lengths in self.sequence_lengths:
                for start in range(0, len(prefix_lengths), chunk_size):
                    chunk = prefix_lengths[start : start + chunk_size].astype(np.int32)
                    writer.idx_writer.write(chunk.tobytes(order="C"))

            pointer_offset = 0
            itemsize = 4 if self.dtype == np.int32 else 2
            for prefix_lengths in self.sequence_lengths:
                for start in range(0, len(prefix_lengths), chunk_size):
                    chunk = prefix_lengths[start : start + chunk_size].astype(np.int64)
                    pointers = (np.cumsum(chunk, dtype=np.int64) - chunk) * itemsize + pointer_offset
                    writer.idx_writer.write(pointers.tobytes(order="C"))
                    if len(chunk):
                        pointer_offset += int(chunk.sum(dtype=np.int64)) * itemsize

            writer.idx_writer.write(np.array([0], dtype=np.int64).tobytes())
            for indices, offset in self.document_indices:
                for start in range(0, len(indices), chunk_size):
                    chunk = indices[start : start + chunk_size] + offset
                    writer.idx_writer.write(chunk.astype(np.int64, copy=False).tobytes(order="C"))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    group = parser.add_argument_group(title="input data")
    group.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path to directory containing all document files to merge",
    )

    group = parser.add_argument_group(title="output data")
    group.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Path to merged output file prefix",
    )

    args = parser.parse_args()

    assert os.path.isdir(args.input_dir), f"ERROR: {args.input_dir} is not a directory or does not exist"  # noqa: S101

    output_dir = os.path.dirname(args.output_prefix) or "."
    assert os.path.isdir(output_dir), (  # noqa: S101
        f"ERROR: {output_dir} is not a directory or does not exist"
    )

    return args


def merge_file_prefixes(input_dir: str, output_prefix: str) -> None:
    prefixes = set()
    for basename in os.listdir(input_dir):
        prefix, ext = os.path.splitext(basename)

        if ext not in {".bin", ".idx"}:
            continue

        if prefix in prefixes:
            continue

        if not os.path.isfile(os.path.join(input_dir, basename)):
            continue

        ext_pair = ".bin" if ext == ".idx" else ".idx"
        assert os.path.isfile(os.path.join(input_dir, prefix + ext_pair)), (  # noqa: S101
            f"ERROR: {ext_pair} file not provided for {os.path.join(input_dir, prefix)}"
        )

        prefixes.add(prefix)

    if not prefixes:
        msg = f"ERROR: No valid file prefix pairs found in {input_dir}"
        raise ValueError(msg)

    builder = None
    for prefix in sorted(prefixes):
        if builder is None:
            _, _, dtype = extract_index_contents(os.path.join(input_dir, prefix + ".idx"))
            builder = IndexedDatasetBuilder(output_prefix + ".bin", dtype=dtype)

        builder.add_index(os.path.join(input_dir, prefix))

    builder.finalize(output_prefix + ".idx")


if __name__ == "__main__":
    args = get_args()
    merge_file_prefixes(args.input_dir, args.output_prefix)
