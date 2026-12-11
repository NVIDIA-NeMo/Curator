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

import struct
import tarfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fsspec.implementations.local import LocalFileSystem
from PIL import Image, TiffImagePlugin

from nemo_curator.stages.interleaved.utils.materialization import (
    _build_global_range_index,
    _build_image_mask,
    _classify_rows,
    _extract_tiff_frame,
    _fill_range_read_rows,
    _fill_tar_extract_rows,
    _init_materialization_buffers,
    _scatter_range_blobs,
    materialize_task_binary_content,
)
from nemo_curator.tasks import InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA

from .conftest import build_jpeg_in_tiff, build_multi_frame_tiff, make_image_row, make_image_task, write_tar

# --- _classify_rows edge cases ---


@pytest.mark.parametrize(
    "path_val",
    [pytest.param(float("nan"), id="nan_path"), pytest.param("", id="empty_path")],
)
def test_classify_rows_missing_uri_variants(path_val: object) -> None:
    df = pd.DataFrame(
        {
            "_src_uri": [path_val],
            "_src_member": [None],
            "_src_offset": [None],
            "_src_size": [None],
        }
    )
    result = _classify_rows(df, pd.Series([True]))
    assert result.missing == [0]


@pytest.mark.parametrize("damage", ["truncated", "garbage", "link loop"])
def test_broken_tar_marks_its_rows(tmp_path: Path, damage: str) -> None:
    """Whatever a broken or crafted archive raises is its rows' error, so the error policy can drop them."""
    tar_path = write_tar(tmp_path / "s.tar.gz", {"img.jpg": np.random.default_rng(0).bytes(1 << 16)}, "w:gz")
    data = Path(tar_path).read_bytes()
    if damage == "truncated":  # EOFError
        Path(tar_path).write_bytes(data[: len(data) // 2])
    elif damage == "garbage":  # zlib.error
        Path(tar_path).write_bytes(data[:64] + b"\xff" * 64 + data[128:])
    else:  # RecursionError: a symbolic link to itself
        link = tarfile.TarInfo("img.jpg")
        link.type, link.linkname = tarfile.SYMTYPE, "img.jpg"
        with tarfile.open(tar_path, "w") as tf:
            tf.addfile(link)
    binary_values, error_values = [None], [None]
    _fill_tar_extract_rows({tar_path: [(0, "img.jpg", None)]}, {}, binary_values, error_values)
    assert error_values == ["failed to read path"]


def test_materialize_leaves_no_helper_columns(tmp_path: Path) -> None:
    path = tmp_path / "img.jpg"
    path.write_bytes(b"abc")
    task = make_image_task([make_image_row(path=str(path))])
    assert list(materialize_task_binary_content(task).to_pandas().columns) == INTERLEAVED_SCHEMA.names


def test_materialize_limits_refuse_rows_outside_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the limits set, a row outside them gets an error and no bytes, and no read goes past the cap + 1."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "small.bin").write_bytes(b"s" * 50)
    (allowed / "big.bin").write_bytes(b"b" * 100)
    (tmp_path / "secret.bin").write_bytes(b"secret")
    tar = write_tar(allowed / "s.tar", {"small.jpg": b"s" * 50, "big.jpg": b"b" * 100})
    prefix = f"{allowed}/"
    cases = [  # (row, error)
        (make_image_row(f"{prefix}small.bin"), None),
        (make_image_row(f"{prefix}big.bin", byte_offset=0, byte_size=50), None),
        (make_image_row(tar, member="small.jpg"), None),
        (make_image_row(f"{prefix}big.bin"), "larger than max_bytes"),
        (make_image_row(f"{prefix}big.bin", byte_offset=0, byte_size=60), "larger than max_bytes"),
        (make_image_row(tar, member="big.jpg"), "larger than max_bytes"),
        (make_image_row(str(tmp_path / "secret.bin")), "uri not allowed"),
        # The size is checked before a frame is cut from the bytes.
        ({**make_image_row(f"{prefix}big.bin"), "source_frame_index": 0}, "larger than max_bytes"),
        ({**make_image_row(tar, member="big.jpg"), "source_frame_index": 0}, "larger than max_bytes"),
        (make_image_row(f"{prefix}small.bin::file://{tmp_path}/secret.bin"), "uri not allowed"),
        # URL parsers drop tabs and newlines and resolve "..", also before "?" or "#": none may leave the prefix.
        *[
            (make_image_row(f"{prefix}{way_out}secret.bin"), "uri not allowed")
            for way_out in (
                "../",
                "%2e%2e/",
                ".\t./",
                ".\n./",
                "..\r/",
                "%2e\t%2e/",
                "%\t2e%\t2e/",
                "..?",
                "..#",
                "%2e%2e?",
            )
        ],
    ]
    task = make_image_task([row for row, _ in cases])
    member_reads = []
    read = tarfile.ExFileObject.read
    monkeypatch.setattr(
        tarfile.ExFileObject, "read", lambda self, size=-1: member_reads.append(size) or read(self, size)
    )

    def sizes(out: pd.DataFrame) -> list[int | None]:
        return [len(content) if isinstance(content, bytes) else None for content in out["binary_content"]]

    with patch.object(LocalFileSystem, "cat_ranges", autospec=True, side_effect=LocalFileSystem.cat_ranges) as cat:
        out = materialize_task_binary_content(task, uri_prefixes=prefix, max_bytes=50).to_pandas()

    assert [None if pd.isna(error) else error for error in out["materialize_error"]] == [error for _, error in cases]
    assert sizes(out) == [50] * 3 + [None] * (len(cases) - 3)
    _, paths, _, ends = cat.call_args.args
    assert all(path.startswith(prefix) for path in paths)
    # A whole-file read and a tar member read stop one byte past the cap; a larger recorded size is never read.
    assert (max(ends), set(member_reads)) == (51, {51})

    # Without limits the same rows are read, also the one outside the prefix.
    assert sizes(materialize_task_binary_content(task).to_pandas())[:7] == [50, 50, 50, 100, 60, 100, len(b"secret")]
    # An empty list allows nothing.
    assert set(materialize_task_binary_content(task, uri_prefixes=[]).to_pandas()["materialize_error"]) == {
        "uri not allowed"
    }


def _tiled_tiff(size: tuple[int, int], tile: tuple[int, int], orientation: int = 1) -> bytes:
    """A grey TIFF of *size* stored as one tile of *tile* pixels, which Pillow reads but cannot write."""
    data = zlib.compress(bytes(tile[0] * tile[1]))
    tags = [(256, 4, size[0]), (257, 4, size[1]), (258, 3, 8), (259, 3, 8), (262, 3, 1)]  # size, depth, deflate
    tags += [(274, 3, orientation), (277, 3, 1)]
    tags += [(322, 4, tile[0]), (323, 4, tile[1]), (324, 4, 8), (325, 4, len(data))]  # tile size, offset and length
    ifd = struct.pack("<H", len(tags)) + b"".join(
        struct.pack("<HHII", tag, kind, 1, value) for tag, kind, value in tags
    )
    return b"II*\x00" + struct.pack("<I", 8 + len(data)) + data + ifd + bytes(4)


def test_max_bytes_refuses_a_frame_by_its_pixels_before_decoding_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small compressed TIFF can hold a frame that decodes to gigabytes: its header decides, with no decode."""
    # 30000, 300, 25600 and 24200 bytes of pixels: three bands of one byte, then one band of four and of two bytes
    sizes = (("RGB", 100), ("RGB", 10), ("F", 80), ("I;16", 110))
    frames = [Image.new(mode, (side, side)) for mode, side in sizes]
    cap = 20000  # under the pixel bytes of frames 0, 2 and 3, over their pixel counts: bands and sample size count
    tiff = BytesIO()
    frames[0].save(tiff, format="TIFF", save_all=True, append_images=frames[1:], compression="tiff_lzw")
    assert len(tiff.getvalue()) < cap  # the file itself is inside the cap
    (tmp_path / "f.tiff").write_bytes(tiff.getvalue())
    tiled = {
        "tile.tiff": _tiled_tiff((10, 10), (256, 256)),  # 100 pixels in a tile of 65536
        # Rotated frames of 400 pixels: Pillow reports their size swapped, the header has the stored one.
        "wide.tiff": _tiled_tiff((200, 2), (200, 2), orientation=6),
        "tall.tiff": _tiled_tiff((2, 200), (2, 200), orientation=6),
    }
    for name, data in tiled.items():
        (tmp_path / name).write_bytes(data)
    tar = write_tar(tmp_path / "f.tar", {"f.tiff": tiff.getvalue()})
    rows = [
        {**make_image_row(source, member=member, content_type="image/tiff"), "source_frame_index": frame}
        for source, member in ((str(tmp_path / "f.tiff"), None), (tar, "f.tiff"))
        for frame in range(len(frames))
    ]
    rows += [
        {**make_image_row(str(tmp_path / name), content_type="image/tiff"), "source_frame_index": 0} for name in tiled
    ]
    decoded = set()  # (size, tile width) of every TIFF frame that is decoded: each decode goes through load()
    load = TiffImagePlugin.TiffImageFile.load
    monkeypatch.setattr(
        TiffImagePlugin.TiffImageFile,
        "load",
        lambda self: decoded.add((self.size, self.tag_v2.get(322))) or load(self),
    )

    out = materialize_task_binary_content(make_image_task(rows), max_bytes=cap).to_pandas()

    errors = [None if pd.isna(error) else error for error in out["materialize_error"]]
    refused = "larger than max_bytes"
    assert errors == [refused, None, refused, refused] * 2 + [refused, None, None]
    # Only the small frame and the rotated ones, never the tiled one of the same size as the small frame.
    assert decoded == {((10, 10), None), ((2, 200), 200), ((200, 2), 2)}
    assert materialize_task_binary_content(make_image_task(rows)).to_pandas()["materialize_error"].isna().all()


def test_uri_prefixes_do_not_follow_an_http_redirect() -> None:
    """An allowed host cannot send a read elsewhere: under a prefix list a redirect is the row's error."""
    pytest.importorskip("aiohttp")  # fsspec's HTTP filesystem
    requested = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            requested.append((self.path, self.headers.get("X-Caller")))
            redirect = self.path.startswith("/allowed/")
            self.send_response(302 if redirect else 200)
            self.send_header("Location" if redirect else "X-Unused", "/secret")
            self.send_header("Content-Length", "0" if redirect else "6")
            self.end_headers()
            if not redirect and self.command == "GET":
                self.wfile.write(b"secret")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        # One row is read as a byte range, the other by opening the uri as an archive.
        task = make_image_task(
            [make_image_row(f"{base}/allowed/a.jpg"), make_image_row(f"{base}/allowed/a.tar", member="a.jpg")]
        )

        # The caller's own HTTP options stay in force, and none of them brings the redirect back.
        caller = {"raise_for_status": True, "http": {"client_kwargs": {"headers": {"X-Caller": "1"}}}}
        for options, header in (({}, None), (caller, "1")):
            requested.clear()
            out = materialize_task_binary_content(
                task, io_kwargs={"storage_options": options}, uri_prefixes=f"{base}/allowed/"
            ).to_pandas()
            assert list(out["materialize_error"]) == [
                f"range read error for member '{base}/allowed/a.jpg'",
                "failed to read path",
            ]
            assert set(requested) == {("/allowed/a.jpg", header), ("/allowed/a.tar", header)}

        # Without a prefix list the redirect is followed, as before.
        assert materialize_task_binary_content(task).to_pandas()["binary_content"][0] == b"secret"
        server.shutdown()


@pytest.mark.parametrize(
    ("limits", "error"),
    [
        ({"uri_prefixes": ""}, ValueError),  # an empty prefix allows every uri
        ({"uri_prefixes": ["/a/", ""]}, ValueError),
        ({"uri_prefixes": [Path("/a")]}, ValueError),
        ({"max_bytes": -1}, ValueError),
        ({"max_bytes": 1e6}, TypeError),  # a float end makes every whole-object read fail
    ],
)
def test_materialize_limits_refuse_values_that_would_not_limit(limits: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        materialize_task_binary_content(make_image_task([make_image_row("/a/img.jpg")]), **limits)


@pytest.mark.parametrize(("frame", "expected"), [(None, None), (float("nan"), None), (pd.NA, None), (2.0, 2)])
def test_classify_rows_frame_index(frame: object, expected: int | None) -> None:
    df = pd.DataFrame(
        {
            "_src_uri": ["/img.tiff"],
            "_src_member": [None],
            "_src_offset": [None],
            "_src_size": [None],
            "_src_frame_index": pd.Series([frame], dtype=object),
        }
    )
    assert _classify_rows(df, pd.Series([True])).range_read["/img.tiff"][0][-1] == expected


def test_classify_rows_zero_size_member_is_extracted_from_the_tar() -> None:
    df = pd.DataFrame(
        {
            "_src_uri": ["/shard.tar"],
            "_src_member": ["img.jpg"],
            "_src_offset": [100],
            "_src_size": [0],
        }
    )
    result = _classify_rows(df, pd.Series([True]))
    assert "/shard.tar" in result.tar_extract
    assert not result.range_read


def test_materialize_size_without_offset_reads_prefix(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    path.write_bytes(b"abcTRAILING")
    task = make_image_task([make_image_row(path=str(path), byte_size=3)])

    result = materialize_task_binary_content(task).to_pandas()

    assert result.loc[0, "binary_content"] == b"abc"


# --- _extract_tiff_frame ---


def _make_jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("image_bytes", "frame_index"),
    [
        pytest.param(None, 0, id="non_tiff_passthrough"),
        pytest.param(None, 99, id="oob_frame_returns_none"),
        pytest.param(b"not-an-image", 0, id="corrupt_returns_none"),
    ],
)
def test_extract_tiff_frame_variants(image_bytes: bytes | None, frame_index: int) -> None:
    if image_bytes is None and frame_index == 0:
        jpeg_bytes = _make_jpeg_bytes()
        result = _extract_tiff_frame(jpeg_bytes, frame_index)
        assert result == jpeg_bytes
    elif image_bytes is None and frame_index == 99:
        tiff_bytes = build_multi_frame_tiff(1)
        result = _extract_tiff_frame(tiff_bytes, frame_index)
        assert result is None
    else:
        result = _extract_tiff_frame(image_bytes, frame_index)
        assert result is None


def test_extract_tiff_frame_jpeg_in_tiff_preserves_pixels() -> None:
    """Regression: JPEG-compressed TIFF frames must not corrupt pixel values.

    MINT-1T PDFs are stored as JPEG-in-TIFF multi-frame files.  Previously,
    _extract_tiff_frame reused the source JPEG compression when saving the
    extracted frame; JPEG does not support alpha channels, which caused wrong
    pixel values and a corrupted alpha channel on RGBA frames.
    """
    tiff_bytes = build_jpeg_in_tiff(n_frames=2)
    orig = Image.open(BytesIO(tiff_bytes))
    for frame_index in range(2):
        orig.seek(frame_index)
        orig_arr = np.array(orig)

        result = _extract_tiff_frame(tiff_bytes, frame_index)
        assert result is not None
        result_img = Image.open(BytesIO(result))
        assert result_img.mode == orig.mode
        assert result_img.size == orig.size
        # All pixels must be identical (lossless round-trip after JPEG decode)
        assert np.array_equal(np.array(result_img), orig_arr), f"Frame {frame_index}: pixel mismatch after extraction"


# --- _fill_tar_extract_rows ---


@pytest.mark.parametrize(
    ("tar_path_factory", "member", "frame_index", "expected_error"),
    [
        pytest.param(lambda _: "/nonexistent/path.tar", "img.jpg", None, "failed to read path", id="bad_tar_path"),
        pytest.param(
            lambda tmp: write_tar(tmp / "oob.tar", {"doc.tiff": build_multi_frame_tiff(1)}),
            "doc.tiff",
            99,
            "failed to extract frame",
            id="oob_frame",
        ),
    ],
)
def test_fill_tar_extract_rows_errors(
    tmp_path: Path,
    tar_path_factory: object,
    member: str,
    frame_index: int | None,
    expected_error: str,
) -> None:
    tar_path = tar_path_factory(tmp_path)
    groups = {tar_path: [(0, member, frame_index)]}
    binary_values: list[object] = [None]
    error_values: list[str | None] = [None]
    _fill_tar_extract_rows(groups, {}, binary_values, error_values)
    assert error_values[0] is not None
    assert expected_error in error_values[0]


# --- _scatter_range_blobs ---


def _make_range_setup(
    filename: str, offset: int, size: int, frame_index: int | None = None
) -> tuple[
    list[tuple[str, int, int]],
    dict[tuple[str, int, int], list[tuple[int, str, int | None]]],
    list[object],
    list[str | None],
]:
    key = (filename, offset, size)
    return [key], {key: [(0, filename, frame_index)]}, [None], [None]


@pytest.mark.parametrize(
    ("blob", "expected_error_substr"),
    [
        pytest.param(RuntimeError("fail"), "range read error", id="exception_blob"),
        pytest.param(None, "incomplete range read", id="none_blob"),
        pytest.param(b"cut", "incomplete range read", id="short_blob"),
    ],
)
def test_scatter_range_blobs_error_cases(blob: object, expected_error_substr: str) -> None:
    range_keys, unique_ranges, binary_values, error_values = _make_range_setup("img.jpg", 0, 10)
    _scatter_range_blobs([blob], range_keys, unique_ranges, binary_values, error_values)
    assert error_values[0] is not None
    assert expected_error_substr in error_values[0]


def test_scatter_range_blobs_accepts_empty_range() -> None:
    range_keys, unique_ranges, binary_values, error_values = _make_range_setup("empty", 0, 0)
    _scatter_range_blobs([b""], range_keys, unique_ranges, binary_values, error_values)
    assert binary_values[0] == b""
    assert error_values[0] is None


def test_scatter_range_blobs_bytearray_conversion() -> None:
    range_keys, unique_ranges, binary_values, error_values = _make_range_setup("img.jpg", 0, 10)
    _scatter_range_blobs([bytearray(b"image-data")], range_keys, unique_ranges, binary_values, error_values)
    assert binary_values[0] == b"image-data"
    assert isinstance(binary_values[0], bytes)
    assert error_values[0] is None


@pytest.mark.parametrize(
    ("n_frames", "frame_index", "expect_success", "expected_error_substr"),
    [
        pytest.param(3, 1, True, None, id="valid_frame"),
        pytest.param(1, 99, False, "failed to extract frame", id="oob_frame"),
    ],
)
def test_scatter_range_blobs_tiff_frame(
    n_frames: int,
    frame_index: int,
    expect_success: bool,
    expected_error_substr: str | None,
) -> None:
    tiff_bytes = build_multi_frame_tiff(n_frames)
    range_keys, unique_ranges, binary_values, error_values = _make_range_setup(
        "doc.tiff", 0, len(tiff_bytes), frame_index
    )
    _scatter_range_blobs([tiff_bytes], range_keys, unique_ranges, binary_values, error_values)
    if expect_success:
        assert binary_values[0] is not None
        assert error_values[0] is None
        assert Image.open(BytesIO(binary_values[0])).n_frames == 1
    else:
        assert error_values[0] is not None
        assert expected_error_substr in error_values[0]


# --- _fill_range_read_rows ---


def test_fill_range_read_rows_url_to_fs_failure() -> None:
    groups = {"bad://path": [(0, "img.jpg", 100, 200, None)]}
    binary_values: list[object] = [None]
    error_values: list[str | None] = [None]
    with patch(
        "nemo_curator.stages.interleaved.utils.materialization.url_to_fs",
        side_effect=ValueError("bad"),
    ):
        _fill_range_read_rows(groups, {}, binary_values, error_values)
    assert error_values[0] == "failed to resolve filesystem"


def test_build_global_range_index_groups_by_filesystem(tmp_path: Path) -> None:
    """Paths on different filesystems produce separate (fs, unique_ranges) groups."""
    import fsspec

    local_path = str(tmp_path / "a.bin")
    Path(local_path).write_bytes(b"x" * 64)

    mem_path = "memory://test_group_index/b.bin"
    with fsspec.open(mem_path, "wb") as f:
        f.write(b"y" * 64)

    groups = {
        local_path: [(0, "m0", 0, 8, None)],
        mem_path: [(1, "m1", 0, 8, None)],
    }
    error_values: list[str | None] = [None, None]
    result = _build_global_range_index(groups, {}, error_values)

    # Two distinct filesystem backends → two groups
    assert len(result) == 2
    fs_types = {type(fs).__name__ for fs, _ in result}
    assert "LocalFileSystem" in fs_types
    assert "MemoryFileSystem" in fs_types
    assert all(e is None for e in error_values)


def test_fill_range_read_rows_mixed_filesystems(tmp_path: Path) -> None:
    """Range reads work correctly when groups span local and in-memory filesystems."""
    import fsspec

    # Local file: embed target bytes at a known offset
    local_payload = b"LOCAL_PAYLOAD"
    local_prefix = b"HEADER_PREFIX_"
    local_content = local_prefix + local_payload + b"_SUFFIX"
    local_file = tmp_path / "local.bin"
    local_file.write_bytes(local_content)
    local_path = str(local_file)

    # Memory file: embed target bytes at a known offset
    mem_payload = b"MEMORY_PAYLOAD"
    mem_prefix = b"MEM_PREFIX_"
    mem_content = mem_prefix + mem_payload + b"_SUFFIX"
    mem_path = "memory://test_mixed_fs/data.bin"
    with fsspec.open(mem_path, "wb") as f:
        f.write(mem_content)

    groups = {
        local_path: [(0, "local_member", len(local_prefix), len(local_payload), None)],
        mem_path: [(1, "mem_member", len(mem_prefix), len(mem_payload), None)],
    }
    binary_values: list[object] = [None, None]
    error_values: list[str | None] = [None, None]

    _fill_range_read_rows(groups, {}, binary_values, error_values)

    assert binary_values[0] == local_payload
    assert binary_values[1] == mem_payload
    assert error_values[0] is None
    assert error_values[1] is None


# --- _init_materialization_buffers ---


@pytest.mark.parametrize(
    "drop_col",
    [pytest.param("materialize_error", id="no_materialize_error"), pytest.param("binary_content", id="no_binary")],
)
def test_init_materialization_buffers_missing_column(drop_col: str) -> None:
    df = pd.DataFrame({"modality": ["image"], "binary_content": [None], "materialize_error": [None]})
    df = df.drop(columns=[drop_col])
    binary_values, error_values = _init_materialization_buffers(df)
    assert len(binary_values) == 1
    assert len(error_values) == 1


# --- _build_image_mask ---


@pytest.mark.parametrize(
    ("df_data", "kwargs", "expected"),
    [
        pytest.param(
            {"other": [1, 2]},
            {"only_missing_binary": True, "image_content_types": None},
            [False, False],
            id="no_modality_column",
        ),
        pytest.param(
            {
                "modality": ["image", "image"],
                "content_type": ["image/jpeg", "image/png"],
                "binary_content": [None, None],
            },
            {"only_missing_binary": True, "image_content_types": ("image/jpeg",)},
            [True, False],
            id="content_type_filter",
        ),
        pytest.param(
            {
                "modality": ["image", "image"],
                "content_type": ["image/jpeg", "image/jpeg"],
                "binary_content": [b"existing", None],
            },
            {"only_missing_binary": False, "image_content_types": None},
            [True, True],
            id="only_missing_binary_false",
        ),
    ],
)
def test_build_image_mask(df_data: dict, kwargs: dict, expected: list[bool]) -> None:
    mask = _build_image_mask(pd.DataFrame(df_data), **kwargs)
    assert mask.tolist() == expected


# --- materialize_task_binary_content with content_type filter ---


def test_materialize_with_content_type_filter(tmp_path: Path) -> None:
    jpeg_bytes = b"jpeg-data"
    png_bytes = b"png-data"
    jpeg_path = tmp_path / "img.jpg"
    png_path = tmp_path / "img.png"
    jpeg_path.write_bytes(jpeg_bytes)
    png_path.write_bytes(png_bytes)

    rows = [
        make_image_row(path=str(jpeg_path), content_type="image/jpeg"),
        {**make_image_row(path=str(png_path), content_type="image/png"), "position": 1},
    ]
    task = make_image_task(rows)
    result = materialize_task_binary_content(task, image_content_types=("image/jpeg",))
    df = result.to_pandas()
    assert df.loc[0, "binary_content"] == jpeg_bytes
    assert df.loc[1, "binary_content"] is None or pd.isna(df.loc[1, "binary_content"])


def test_materialize_with_only_missing_binary_false(tmp_path: Path) -> None:
    new_bytes = b"fresh-image"
    img_path = tmp_path / "img.jpg"
    img_path.write_bytes(new_bytes)

    rows = [
        {
            "sample_id": "s1",
            "position": 0,
            "modality": "image",
            "content_type": "image/jpeg",
            "text_content": None,
            "binary_content": b"old-bytes",
            "source_ref": InterleavedBatch.build_source_ref(str(img_path)),
            "materialize_error": None,
        }
    ]
    task = InterleavedBatch(
        dataset_name="d",
        data=pa.Table.from_pylist(rows, schema=INTERLEAVED_SCHEMA),
    )
    result = materialize_task_binary_content(task, only_missing_binary=False)
    df = result.to_pandas()
    assert df.loc[0, "binary_content"] == new_bytes


def test_materialize_preserves_passthrough_columns_with_src_prefix(tmp_path: Path) -> None:
    """User passthrough columns starting with '_src_' must survive materialization unchanged.

    Previously, the cleanup step used startswith('_src_') which silently dropped any
    user column whose JSON key happened to start with that prefix (e.g. '_src_html').
    """
    img_path = tmp_path / "img.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)  # minimal JPEG header

    rows = [
        {
            "sample_id": "s1",
            "position": 0,
            "modality": "image",
            "content_type": "image/jpeg",
            "text_content": None,
            "binary_content": None,
            "source_ref": InterleavedBatch.build_source_ref(str(img_path)),
            "materialize_error": None,
            "_src_html": "keep-me",
            "_src_metadata": "also-keep-me",
        }
    ]
    schema_with_passthrough = INTERLEAVED_SCHEMA.append(pa.field("_src_html", pa.string())).append(
        pa.field("_src_metadata", pa.string())
    )
    task = InterleavedBatch(
        dataset_name="d",
        data=pa.Table.from_pylist(rows, schema=schema_with_passthrough),
    )
    result = materialize_task_binary_content(task)
    df = result.to_pandas()

    assert "_src_html" in df.columns, "_src_html passthrough column was dropped"
    assert "_src_metadata" in df.columns, "_src_metadata passthrough column was dropped"
    assert df.loc[0, "_src_html"] == "keep-me"
    assert df.loc[0, "_src_metadata"] == "also-keep-me"
