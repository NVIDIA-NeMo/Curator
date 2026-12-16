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

import io
import subprocess
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
import requests

from nemo_curator.stages.text.download.common_crawl.download import CommonCrawlWARCDownloader, CommonCrawlWARCReader
from nemo_curator.stages.text.download.utils import check_s5cmd_installed
from nemo_curator.tasks import DocumentBatch


class TestCommonCrawlWARCDownloader:
    """Test suite for CommonCrawlWARCDownloader."""

    @mock.patch("subprocess.run", return_value=mock.Mock(returncode=0))
    def test_download_to_path_wget(self, mock_run: mock.Mock, tmp_path: Path) -> None:
        """Test _download_to_path with wget (use_aws_to_download=False)."""
        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=False, verbose=False)

        url = "http://dummy/commoncrawl.warc"
        temp_path = str(tmp_path / "temp_file.tmp")

        success, error_message = downloader._download_to_path(url, temp_path)

        assert success is True
        assert error_message is None
        mock_run.assert_called_once_with(
            ["wget", url, "-O", temp_path, "--retry-on-http-error=503", "--waitretry=5", "--tries=5"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @mock.patch("nemo_curator.stages.text.download.common_crawl.download.check_s5cmd_installed", return_value=True)
    @mock.patch("subprocess.run", return_value=mock.Mock(returncode=0))
    def test_download_to_path_s3(self, mock_run: mock.Mock, mock_s5cmd_check: mock.Mock, tmp_path: Path) -> None:
        """Test _download_to_path with s5cmd (use_aws_to_download=True)."""

        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=True, verbose=False)

        url = "http://dummy/crawl-data/CC-MAIN-2024-10/segments/1234567890/warc/CC-MAIN-123.warc.gz"
        temp_path = str(tmp_path / "temp_file.tmp")

        success, error_message = downloader._download_to_path(url, temp_path)

        assert success is True
        assert error_message is None
        expected_s3_url = "s3://commoncrawl/crawl-data/CC-MAIN-2024-10/segments/1234567890/warc/CC-MAIN-123.warc.gz"
        mock_run.assert_called_once_with(
            ["s5cmd", "cp", expected_s3_url, temp_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @mock.patch("subprocess.run", return_value=mock.Mock(returncode=0))
    def test_download_to_path_verbose_logging(self, mock_run: mock.Mock, tmp_path: Path) -> None:
        """Test _download_to_path with verbose logging enabled."""
        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=False, verbose=True)

        url = "http://dummy/commoncrawl.warc"
        temp_path = str(tmp_path / "temp_file.tmp")

        success, error_message = downloader._download_to_path(url, temp_path)

        assert success is True
        assert error_message is None
        mock_run.assert_called_once_with(
            ["wget", url, "-O", temp_path, "--retry-on-http-error=503", "--waitretry=5", "--tries=5"],
            stdout=None,
            stderr=None,
        )

    @mock.patch("subprocess.run", return_value=mock.Mock(returncode=0))
    def test_download_to_path_quiet(self, mock_run: mock.Mock, tmp_path: Path) -> None:
        """Test _download_to_path with quiet mode (verbose=False)."""
        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=False, verbose=False)

        url = "http://dummy/commoncrawl.warc"
        temp_path = str(tmp_path / "temp_file.tmp")

        success, error_message = downloader._download_to_path(url, temp_path)

        assert success is True
        assert error_message is None
        mock_run.assert_called_once_with(
            ["wget", url, "-O", temp_path, "--retry-on-http-error=503", "--waitretry=5", "--tries=5"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @mock.patch("subprocess.run", return_value=mock.Mock(returncode=1, stderr=b"Download failed"))
    def test_download_to_path_failed(self, mock_run: mock.Mock, tmp_path: Path) -> None:
        """Test _download_to_path with failed download."""
        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=False, verbose=False)

        url = "http://dummy/commoncrawl.warc"
        temp_path = str(tmp_path / "temp_file.tmp")

        success, error_message = downloader._download_to_path(url, temp_path)

        assert success is False
        assert error_message == "Download failed"
        mock_run.assert_called_once_with(
            ["wget", url, "-O", temp_path, "--retry-on-http-error=503", "--waitretry=5", "--tries=5"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def test_check_s5cmd_installed_true(self) -> None:
        """Test check_s5cmd_installed when s5cmd is available."""
        with mock.patch("nemo_curator.stages.text.download.utils.subprocess.run") as mock_run:
            mock_run.return_value = None
            result = check_s5cmd_installed()
            assert result is True

    def test_check_s5cmd_installed_false(self) -> None:
        """Test check_s5cmd_installed when s5cmd is not available."""
        with mock.patch("nemo_curator.stages.text.download.utils.subprocess.run", side_effect=FileNotFoundError):
            result = check_s5cmd_installed()
            assert result is False

    @mock.patch("nemo_curator.stages.text.download.common_crawl.download.check_s5cmd_installed", return_value=False)
    def test_init_aws_download_without_s5cmd(self, mock_s5cmd_check: mock.Mock, tmp_path: Path) -> None:
        """Test initialization with AWS download but s5cmd not installed."""
        with pytest.raises(RuntimeError, match="s5cmd is not installed"):
            CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=True, verbose=False)

    def test_url_to_output_name_conversion(self, tmp_path: Path) -> None:
        """Test conversion of URL to output filename."""
        downloader = CommonCrawlWARCDownloader(str(tmp_path), use_aws_to_download=False, verbose=False)

        url = "https://data.commoncrawl.org/crawl-data/CC-MAIN-2021-10/segments/12345/warc/file.warc.gz"
        expected_name = "crawl-data-CC-MAIN-2021-10-segments-12345-warc-file.warc.gz"

        result = downloader._get_output_filename(url)
        assert result == expected_name


@pytest.mark.parametrize("use_s3", [False, True])
@pytest.mark.parametrize(
    "filename",
    [
        "https://example.invalid/file",
        "//example.invalid/file",
        "/file",
        "s3://other/file",
        "../file",
        "a/../../file",
        "a/./file",
        "a//file",
        "a/",
        "",
        "a?key=value",
        "a#fragment",
        "a%2f..%2ffile",
        "a\\file",
        "a\nfile",
        "a\tfile",
        " file",
        None,
        123,
    ],
)
def test_reader_rejects_destination_overrides(filename: object, use_s3: bool) -> None:
    reader = CommonCrawlWARCReader(use_s3=use_s3)
    row = pd.Series({"warc_filename": filename, "warc_record_offset": 0, "warc_record_length": 10})
    with mock.patch.object(reader, "_get_session") as session, mock.patch.object(reader, "_get_s3_client") as client:
        fetch = reader._read_warc_record_s3 if use_s3 else reader._read_warc_record
        assert fetch(row) is None
    session.assert_not_called()
    client.assert_not_called()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_reader_does_not_follow_redirects(status: int) -> None:
    reader = CommonCrawlWARCReader(use_s3=False)
    response = requests.Response()
    response.status_code = status
    response.headers["Location"] = "https://example.invalid/redirected"
    response._content = b"redirect body"
    adapter = mock.Mock(spec=requests.adapters.HTTPAdapter)
    adapter.send.return_value = response
    session = requests.Session()
    session.mount("https://", adapter)
    reader._session = session
    row = pd.Series({"warc_filename": "crawl-data/file.warc.gz", "warc_record_offset": 5, "warc_record_length": 10})
    assert reader._read_warc_record(row) is None
    adapter.send.assert_called_once()
    request = adapter.send.call_args.args[0]
    assert request.url == "https://data.commoncrawl.org/crawl-data/file.warc.gz"
    assert request.headers["Range"] == "bytes=5-14"


@pytest.mark.parametrize("use_s3", [False, True])
def test_reader_retains_valid_range_content(use_s3: bool) -> None:
    reader = CommonCrawlWARCReader(use_s3=use_s3)
    row = pd.Series({"warc_filename": "crawl-data/file.warc.gz", "warc_record_offset": 2, "warc_record_length": 5})
    if use_s3:
        reader._s3_client = mock.Mock()
        reader._s3_client.get_object.return_value = {"Body": io.BytesIO(b"hello")}
        assert reader._read_warc_record_s3(row) == b"hello"
        reader._s3_client.get_object.assert_called_once_with(
            Bucket="commoncrawl",
            Key="crawl-data/file.warc.gz",
            Range="bytes=2-6",
        )
    else:
        reader._session = mock.Mock()
        reader._session.get.return_value.status_code = 200
        reader._session.get.return_value.content = b"xxhellotail"
        assert reader._read_warc_record(row) == b"hello"
        reader._session.get.assert_called_once_with(
            "https://data.commoncrawl.org/crawl-data/file.warc.gz",
            headers={"Range": "bytes=2-6"},
            timeout=30,
            allow_redirects=False,
        )


@pytest.mark.parametrize("prefix", ["crawl-data", "crawl-data/file.warc.gz"])
def test_reader_rejects_invalid_stripped_s3_key(prefix: str) -> None:
    reader = CommonCrawlWARCReader(use_s3=True, s3_key_prefix=prefix)
    row = pd.Series({"warc_filename": "crawl-data/file.warc.gz", "warc_record_offset": 0, "warc_record_length": 5})
    with mock.patch.object(reader, "_get_s3_client") as client:
        assert reader._read_warc_record_s3(row) is None
    client.assert_not_called()


@pytest.mark.parametrize("drop_failed", [False, True])
@pytest.mark.parametrize("use_s3", [False, True])
def test_reader_process_handles_rejected_keys(drop_failed: bool, use_s3: bool) -> None:
    reader = CommonCrawlWARCReader(use_s3=use_s3, drop_failed=drop_failed)
    batch = DocumentBatch(
        data=pd.DataFrame(
            {
                "warc_filename": ["//example.invalid/file"],
                "warc_record_offset": [0],
                "warc_record_length": [10],
            }
        ),
        dataset_name="test",
    )
    with mock.patch.object(reader, "_get_session") as session, mock.patch.object(reader, "_get_s3_client") as client:
        result = reader.process(batch).to_pandas()
    if drop_failed:
        assert result.empty
    else:
        assert result["binary_content"].tolist() == [None]
    session.assert_not_called()
    client.assert_not_called()
