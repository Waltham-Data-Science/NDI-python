"""Offline tests of the download retry logic in ndi.cloud.api.files.getFile.

Port of NDI-matlab tests/+ndi/+unittest/+cloud/GetFileRetryTest.m. MATLAB
replaces curl by a function that returns a scripted exit status for each
attempt; here the download session is replaced by one that raises the
matching ``requests`` exception, or answers with an HTTP status.
"""

from __future__ import annotations

from unittest import mock

import pytest
import requests

from ndi.cloud.api import files as files_api

URL = "https://example.com/file?signature=abc"

RESET = requests.exceptions.ConnectionError("connection reset")  # curl 35 / 56
TRUNCATED = requests.exceptions.ChunkedEncodingError("IncompleteRead")  # curl 18


class _Response:
    def __init__(self, status=200, chunks=(b"complete",), error=None):
        self.status_code = status
        self.headers = {}
        self.text = f"HTTP {status} scripted failure"
        self._chunks = chunks
        self._error = error

    def iter_content(self, chunk_size=0):  # noqa: ARG002
        yield from self._chunks
        if self._error is not None:
            raise self._error


class _Session:
    """Answers each get() with the next scripted item."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.script[len(self.calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def download(tmp_path):
    """Run getFile against a script; returns (ok, session, pauses, error_out)."""
    target = tmp_path / "download.bin"

    def run(script):
        session = _Session(script)
        err: dict = {}
        with (
            mock.patch.object(files_api, "_download_session", return_value=session),
            mock.patch.object(files_api.time, "sleep") as sleep,
        ):
            ok = files_api.getFile(URL, target, error_out=err)
        return ok, session, [c.args[0] for c in sleep.call_args_list], err

    run.target = target
    return run


def test_success_runs_once(download):
    ok, session, pauses, err = download([_Response()])
    assert ok
    assert len(session.calls) == 1
    assert pauses == []
    assert err == {}


def test_connection_reset_is_retried(download):
    ok, session, pauses, _ = download([RESET, RESET, _Response()])
    assert ok
    assert len(session.calls) == 3
    assert pauses == [2, 4]  # MATLAB: retryPause * 2^(attempt-1)
    assert download.target.read_bytes() == b"complete"


def test_gives_up_after_three_attempts(download):
    last = requests.exceptions.ReadTimeout("receive failure")
    ok, session, pauses, err = download([RESET, RESET, last, _Response()])
    assert not ok
    assert len(session.calls) == 3
    assert pauses == [2, 4]
    assert err["status"] == 0
    assert "receive failure" in err["body"]


@pytest.mark.parametrize("status", [403, 404, 500])
def test_http_error_is_not_retried(download, status):
    ok, session, _, err = download([_Response(status), _Response()])
    assert not ok
    assert len(session.calls) == 1
    assert err["status"] == status


def test_partial_file_is_removed_on_failure(download):
    ok, session, _, _ = download([_Response(chunks=(b"part",), error=TRUNCATED)] * 3)
    assert not ok
    assert len(session.calls) == 3
    assert not download.target.exists()


def test_a_retry_starts_the_file_again(download):
    ok, _, _, _ = download([_Response(chunks=(b"part",), error=TRUNCATED), _Response()])
    assert ok
    assert download.target.read_bytes() == b"complete"


def test_existing_file_is_kept_on_failure(download):
    download.target.write_bytes(b"earlier")
    ok, _, _, _ = download([_Response(404)])
    assert not ok
    assert download.target.read_bytes() == b"earlier"


def test_request_has_time_limits(download):
    _, session, _, _ = download([_Response()])
    connect, silence = session.calls[0][1]["timeout"]
    assert connect == 30
    assert silence == 120


def test_a_bad_certificate_is_not_retried(download):
    # curl exit 60 is not in MATLAB's isRetryableCurlStatus; exit 35, a failed
    # handshake, is.
    bad = requests.exceptions.SSLError("[SSL: CERTIFICATE_VERIFY_FAILED] self-signed")
    ok, session, _, _ = download([bad, _Response()])
    assert not ok
    assert len(session.calls) == 1

    handshake = requests.exceptions.SSLError("EOF occurred in violation of protocol")
    ok, session, _, _ = download([handshake, _Response()])
    assert ok
    assert len(session.calls) == 2


def test_a_local_write_failure_leaves_no_partial_file(download):
    disk_full = OSError(28, "No space left on device")
    with pytest.raises(OSError, match="No space left"):
        download([_Response(chunks=(b"part",), error=disk_full)])
    assert not download.target.exists()
