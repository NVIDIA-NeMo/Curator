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

"""Validate private PNG provenance across payload and serialization boundaries."""

import io
import json
from collections.abc import Iterable

import cloudpickle
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse import _image_transport as transport


def marked(images: Iterable[bytes | None]) -> dict:
    return {transport.PNG_METADATA_KEY: transport.png_batch_provenance(images)}


@pytest.mark.parametrize("images", [[], [None], [b""], [b"first", None, b"second"]])
def test_provenance_survives_serialization(images: list[bytes | None]):
    metadata = marked(iter(images))
    restored = cloudpickle.loads(cloudpickle.dumps((metadata, images)))
    assert transport.has_png_batch_provenance(*restored)
    assert transport.has_png_batch_provenance(json.loads(json.dumps(metadata)), iter(images))


@pytest.mark.parametrize(
    "changed",
    [
        [b"changed", None, b"second"],
        [b"second", None, b"first"],
        [b"first", b"second"],
        [b"first", None],
        [b"first", None, b"second", None],
        [b"first", b"", b"second"],
    ],
)
def test_mutation_reordering_and_splitting_invalidate_provenance(changed: list[bytes | None]):
    original = [b"first", None, b"second"]
    assert not transport.has_png_batch_provenance(marked(original), changed)


@pytest.mark.parametrize(("left", "right"), [([None], [b""]), ([b"a", b"bc"], [b"ab", b"c"]), ([], [None])])
def test_payload_framing_is_unambiguous(left: list[bytes | None], right: list[bytes | None]):
    assert not transport.has_png_batch_provenance(marked(left), right)


def test_recompression_invalidates_provenance_without_changing_pixels():
    with Image.new("RGB", (33, 21), "red") as image:
        uncompressed = io.BytesIO()
        compressed = io.BytesIO()
        image.save(uncompressed, format="PNG", compress_level=0)
        image.save(compressed, format="PNG", compress_level=9)
    assert uncompressed.getvalue() != compressed.getvalue()
    assert not transport.has_png_batch_provenance(marked([uncompressed.getvalue()]), [compressed.getvalue()])


@pytest.mark.parametrize("field", ["version", "pillow", "zlib", "sha256"])
def test_unrecognized_encoder_or_contract_is_ineligible(field: str):
    marker = transport.png_batch_provenance([b"png"])
    marker[field] = "different"
    assert not transport.has_png_batch_provenance({transport.PNG_METADATA_KEY: marker}, [b"png"])


@pytest.mark.parametrize("codec", ["different-worker-codec", None, ""], ids=["changed", "unknown", "empty"])
def test_worker_needs_a_known_matching_codec(monkeypatch: pytest.MonkeyPatch, codec: str | None):
    # An unknown codec must fail even when the encoder and the receiving worker report the same value.
    if not codec:
        monkeypatch.setattr(transport.features, "version_codec", lambda _codec: codec)
    metadata = marked([b"png"])
    monkeypatch.setattr(transport.features, "version_codec", lambda _codec: codec)
    assert not transport.has_png_batch_provenance(metadata, [b"png"])


@pytest.mark.parametrize("marker", [None, False, "untrusted", {}, {"version": "1"}])
def test_missing_or_malformed_marker_is_ineligible(marker: object):
    assert not transport.has_png_batch_provenance({transport.PNG_METADATA_KEY: marker}, [b"png"])
    assert not transport.has_png_batch_provenance({}, [b"png"])


def test_provenance_remains_compact_for_larger_batches():
    one = transport.png_batch_provenance([b"png"])
    many = transport.png_batch_provenance(b"png" for _ in range(1000))
    assert len(json.dumps(one)) == len(json.dumps(many))
    assert all(isinstance(value, str) for value in many.values())
    assert one != many


def test_invalid_payload_does_not_become_valid_provenance():
    with pytest.raises(TypeError, match="bytes or None"):
        transport.png_batch_provenance(["not bytes"])
    assert not transport.has_png_batch_provenance(marked([b"png"]), ["not bytes"])


class TestImageToBytes:
    def test_roundtrip(self):
        img = Image.new("RGB", (10, 10), color="red")
        data = transport.image_to_bytes(img)
        assert len(data) > 0
        restored = Image.open(io.BytesIO(data))
        assert restored.size == (10, 10)
