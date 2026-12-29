"""
ndi.cloud.api.files - File transfer via presigned URLs.

All functions accept an optional ``client`` keyword argument.  When omitted,
a client is created automatically from environment variables.

MATLAB equivalents: +ndi/+cloud/+api/+files/*.m,
    +implementation/+files/*.m
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

_module_logger = logging.getLogger(__name__)

from pydantic import Field, SkipValidation, validate_call

from ..client import APIResponse, CloudClient, _auto_client
from ._validators import (
    VALIDATE_CONFIG,
    CloudId,
    FilePath,
    NonEmptyStr,
    assert_safe_transfer_url,
)

_Client = Annotated[CloudClient | None, SkipValidation()]

# A CRC-32 as NDI Cloud and S3 encode it: base64 of the 4-byte big-endian
# value, so six base64 characters and '=='. See ndi.fun.file.crc32.
_CRC32_BASE64 = re.compile(r"^[A-Za-z0-9+/]{6}==$")

# POST /files/lookup accepts at most this many uids per call; lookupFiles
# splits longer lists.
LOOKUP_MAX_UIDS = 5000


def _checked_crc32(checksum_crc32: str) -> str:
    if checksum_crc32 and not _CRC32_BASE64.match(checksum_crc32):
        raise ValueError(
            "checksum_crc32 must be the base64 of a 4-byte CRC-32 (e.g. 'NhCmhg=='), "
            f"got {checksum_crc32!r}"
        )
    return checksum_crc32


def _upload_headers(checksum_crc32: str) -> dict[str, str]:
    headers = {"Content-Type": "application/octet-stream"}
    if checksum_crc32:
        # The upload URL signs this header when it was requested with a
        # checksum (NDI Cloud #162), so it must be sent, with the same value.
        headers["x-amz-checksum-crc32"] = checksum_crc32
    return headers


# Terminal job states reported by the bulk-upload service.
_TERMINAL_BULK_STATES = ("complete", "failed")
_ACTIVE_BULK_STATES = ("queued", "extracting")

# Terminal job states reported by the file-tier service. 'superseded' is
# unique to file-tier: a later job for the same file has taken over, so
# polling on is pointless. See ndi-cloud-node/manuals/file-tier-design.md.
_TERMINAL_FILE_TIER_STATES = ("completed", "failed", "superseded")

# Target tiers accepted by the server. PSEUDO_COLD is a non-production
# server-side test target that skips S3 entirely; it is not exposed here as
# a normal option but is accepted at the wire level for callers who need it
# in test environments. See ndi-cloud-node/manuals/file-tier-design.md.
FileTier = Literal[
    "STANDARD",
    "STANDARD_IA",
    "GLACIER_IR",
    "GLACIER",
    "DEEP_ARCHIVE",
]


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getFileUploadURL(
    org_id: NonEmptyStr,
    dataset_id: CloudId,
    file_uid: NonEmptyStr,
    *,
    checksum_crc32: str = "",
    client: _Client = None,
) -> str:
    """GET /datasets/{organizationId}/{datasetId}/files/{file_uid}

    Returns a presigned S3 URL for uploading.

    Args:
        org_id: The organization id.
        dataset_id: The cloud dataset id.
        file_uid: The uid the file will have.
        checksum_crc32: Optional. The file's CRC-32 as base64 of its 4-byte
            big-endian value (:func:`ndi.fun.file.crc32`). When given, the URL
            signs the ``x-amz-checksum-crc32`` header, so the upload must send
            it: pass the same value to :func:`putFiles`. S3 then rejects
            content that does not match, and the cloud records the value as
            the file's ``crc32``.
        client: Authenticated cloud client (auto-created if omitted).

    MATLAB equivalent: +cloud/+api/+files/getFileUploadURL.m
    """
    params = {"checksumCRC32": _checked_crc32(checksum_crc32)} if checksum_crc32 else None
    result = client.get(
        "/datasets/{organizationId}/{datasetId}/files/{file_uid}",
        params=params,
        organizationId=org_id,
        datasetId=dataset_id,
        file_uid=file_uid,
    )
    return result.get("url", "")


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getBulkUploadURL(
    org_id: NonEmptyStr,
    dataset_id: CloudId,
    *,
    client: _Client = None,
) -> str:
    """POST /datasets/{organizationId}/{datasetId}/files/bulk

    Returns a presigned S3 URL for bulk file upload.
    """
    result = client.post(
        "/datasets/{organizationId}/{datasetId}/files/bulk",
        organizationId=org_id,
        datasetId=dataset_id,
    )
    return result.get("url", "")


@validate_call
def putFiles(
    url: NonEmptyStr,
    file_path: FilePath,
    timeout: int = 120,
    *,
    job_id: str = "",
    wait_for_completion: bool = False,
    completion_timeout: float = 60.0,
    checksum_crc32: str = "",
) -> bool:
    """PUT a local file to a presigned S3 URL.

    Args:
        url: Presigned URL.
        file_path: Path to file on disk.
        timeout: Per-request timeout in seconds for the PUT.
        job_id: Bulk-upload job identifier returned by
            :func:`getFileCollectionUploadURL`.  Only meaningful for
            bulk (zip) uploads; ignored for single-file uploads.
        wait_for_completion: If True, after a successful PUT the
            function polls :func:`waitForBulkUpload` and only returns
            once the server has finished extracting the zip (or the
            timeout is hit).  Requires a non-empty ``job_id``.
            Single-file uploads have no server-side job to wait on;
            the signed PUT returning 200 already means done.
        completion_timeout: Overall wait-for-completion deadline, in
            seconds.  Default 60.
        checksum_crc32: The file's CRC-32 (:func:`ndi.fun.file.crc32`).
            Required when the URL came from
            ``getFileUploadURL(..., checksum_crc32=crc)``: that URL signs the
            ``x-amz-checksum-crc32`` header, so it is sent with the same
            value, and S3 rejects content that does not match. Default ``""``
            (no header).

    Returns:
        True on success (and, when ``wait_for_completion`` is True, the
        server-side bulk extraction job reached state ``'complete'``).

    Raises:
        CloudUploadError: On failure.

    MATLAB equivalent: +cloud/+api/+files/putFiles.m
    """
    import requests

    from ..exceptions import CloudUploadError

    assert_safe_transfer_url(url, what="upload URL")
    headers = _upload_headers(_checked_crc32(checksum_crc32))
    file_path = Path(file_path)
    with open(file_path, "rb") as fh:
        resp = requests.put(
            url,
            data=fh,
            headers=headers,
            timeout=timeout,
        )

    if resp.status_code != 200:
        raise CloudUploadError(f"File upload failed (HTTP {resp.status_code}): {resp.text}")

    if wait_for_completion:
        if not job_id:
            # Single-file upload: nothing server-side to wait on.
            return True
        final = waitForBulkUpload(job_id, timeout=completion_timeout)
        state = final.get("state", "") if hasattr(final, "get") else ""
        return state == "complete"

    return True


@validate_call
def putFileBytes(
    url: NonEmptyStr,
    data: bytes,
    timeout: int = 120,
    *,
    checksum_crc32: str = "",
) -> bool:
    """PUT raw bytes to a presigned S3 URL.

    Args:
        url: Presigned URL.
        data: Bytes to upload.
        timeout: Request timeout in seconds.
        checksum_crc32: The bytes' CRC-32 (:func:`ndi.fun.file.crc32ToBase64`
            of ``zlib.crc32(data)``); see :func:`putFiles`.

    Returns:
        True on success.

    Raises:
        CloudUploadError: On failure.
    """
    import requests

    from ..exceptions import CloudUploadError

    assert_safe_transfer_url(url, what="upload URL")
    resp = requests.put(
        url,
        data=data,
        headers=_upload_headers(_checked_crc32(checksum_crc32)),
        timeout=timeout,
    )

    if resp.status_code == 200:
        return True
    raise CloudUploadError(f"Bytes upload failed (HTTP {resp.status_code}): {resp.text}")


@validate_call
def _download_session():
    """Return the module-level ``requests.Session`` used for downloads.

    A single Session lets ``requests`` reuse the underlying HTTPS
    connection across sibling ``getFile`` calls. Every tile of a
    pyramid goes to the same S3 host, so a shared Session amortises
    the TLS handshake (~100-500ms) across N chunks. Thread-safe for
    GET. The pool holds ``_DOWNLOAD_POOL_SIZE`` connections per host:
    the lightsheet fetcher runs up to ``ndi.pyramid.multiscale.MAX_WORKERS``
    (64) downloads at once, and with requests' default of 10 every
    download past the tenth opened a connection of its own and threw it
    away afterwards ("Connection pool is full, discarding connection").

    A previous version opened a fresh connection per call
    (``requests.get(url, ...)``) which added handshake latency to
    every tile. See NDI-python#$(TBD).
    """
    import requests

    session = getattr(_download_session, "_session", None)
    if session is None:
        from requests.adapters import HTTPAdapter

        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=_DOWNLOAD_POOL_SIZE, pool_maxsize=_DOWNLOAD_POOL_SIZE
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _download_session._session = session
    return session


#: Connections kept per host by the download session; matches the most
#: downloads ndi.pyramid.multiscale.MAX_WORKERS runs at once.
_DOWNLOAD_POOL_SIZE = 64


def getFile(
    url: NonEmptyStr,
    target_path: str | Path,
    timeout: int = 120,
    *,
    progress=None,
    error_out: dict | None = None,
) -> bool:
    """Download a file from a presigned URL.

    ``target_path`` is overwritten if it already exists, without warning and
    without a backup. Callers that must not clobber an existing file have to
    check for it themselves.

    ``progress``, if given, is called as ``progress(done, total)`` after each
    chunk, in bytes; *total* is the ``Content-Length`` the server sent, or
    None when it sent none. It is keyword-only so it cannot be mistaken for
    ``timeout``, and it is called from whichever thread is downloading --
    a caller that renders it is responsible for its own locking.

    ``error_out``, if given, is populated on FAILURE (return value
    ``False``) with the HTTP details -- currently ``{"status": int,
    "body": str}`` -- so a caller who needs the status code (e.g. to
    invalidate a cached signed URL that returned S3 403) does not have
    to re-download or infer from a log line. It is not touched on
    success. Kept opt-in so getFile's happy-path signature is unchanged.

    WHY HERE. This is the one place every on-demand fetch passes through:
    the cell table, the contour file, the gene list and every pyramid tile
    all arrive by fetch_cloud_file -> getFile. Reporting anywhere else
    would cover some of the wait and not the rest.

    A download that fails because of the connection (reset, timeout,
    truncated transfer) is attempted up to 3 times, with a pause of 2 s and
    then 4 s, before ``False`` is returned; ``error_out`` then has a
    ``status`` of 0, since no HTTP status describes the failure. HTTP errors
    such as 403 or 404 are returned at once: callers act on them, for
    example to discard an expired signed URL. A retry starts the file again,
    so ``progress`` goes back to a small ``done``. When the download fails,
    a partial file is removed unless ``target_path`` was there before.

    ``timeout`` is the longest silence allowed, in seconds, not a limit on
    the whole transfer. Opening the connection is given 30 s at most.

    MATLAB equivalent: +cloud/+api/+files/getFile.m,
    +cloud/+api/+implementation/+files/GetFile.m
    """
    import requests

    assert_safe_transfer_url(url, what="download URL")
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    file_existed_before = target_path.is_file()

    success = False
    failure: dict[str, Any] = {}
    try:
        for attempt in range(1, _DOWNLOAD_MAX_ATTEMPTS + 1):
            try:
                success, failure = _download_once(url, target_path, timeout, progress)
                break  # success, or an HTTP error that a retry will not fix
            except requests.RequestException as exc:
                failure = {"status": 0, "body": str(exc)[:200]}
                if not _is_retryable_download_error(exc):
                    break
            if attempt < _DOWNLOAD_MAX_ATTEMPTS:
                time.sleep(_DOWNLOAD_RETRY_PAUSE * 2 ** (attempt - 1))
    finally:
        # A transfer that dies part way leaves a truncated file behind, which
        # callers that skip existing files would take for a finished download.
        # A file that was there before is left alone: the download may have
        # failed without touching it.
        if not success and not file_existed_before:
            target_path.unlink(missing_ok=True)

    if success:
        return True

    _module_logger.warning(
        "File download failed (%s) from %s: %s",
        f"HTTP {failure['status']}" if failure["status"] else "connection",
        url[:80],
        failure["body"],
    )
    if error_out is not None:
        error_out.update(failure)
    return False


#: Attempts getFile makes when the connection fails, including the first.
#: MATLAB: GetFile.maxAttempts.
_DOWNLOAD_MAX_ATTEMPTS = 3

#: Seconds before getFile's first retry; doubles each time.
#: MATLAB: GetFile.retryPause.
_DOWNLOAD_RETRY_PAUSE = 2.0

#: Longest getFile waits for a connection to open, in seconds.
#: MATLAB: curl --connect-timeout 30.
_DOWNLOAD_CONNECT_TIMEOUT = 30


def _is_retryable_download_error(exc: Exception) -> bool:
    """True if a ``requests`` exception is a connection failure.

    MATLAB equivalent: GetFile.isRetryableCurlStatus, which lists the curl
    exit statuses for a failed name lookup, connection, TLS handshake, send or
    receive, a timeout, and a transfer that ended early. A certificate that
    does not verify is not in that list (curl exit 60), so it is not here.
    """
    import requests

    if isinstance(exc, requests.exceptions.SSLError):
        return "CERTIFICATE_VERIFY_FAILED" not in str(exc)
    return isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ),
    )


def _download_once(
    url: str, target_path: Path, timeout: int, progress
) -> tuple[bool, dict[str, Any]]:
    """One attempt of :func:`getFile`: ``(success, failure details)``.

    Raises the ``requests`` exception if the connection fails.
    """
    # 256 KiB chunk_size (was 8 KiB). Python iterates once per chunk, and
    # every iteration is a socket read + a progress() callback + GIL
    # contention. 8 KiB meant ~500 iterations per 4 MB tile which caps
    # single-stream throughput well below what the link can actually push;
    # 256 KiB drops that to ~16 iterations and lets the TCP buffer stay
    # full. A larger buffer costs a little peak memory (256 KiB per
    # concurrent download) and gives up nothing.
    resp = _download_session().get(
        url, timeout=(min(_DOWNLOAD_CONNECT_TIMEOUT, timeout), timeout), stream=True
    )
    if resp.status_code == 200:
        total = None
        if progress is not None:
            # Absent on a chunked response, and a caller must cope with that
            # rather than the bar guessing a denominator.
            try:
                total = int(resp.headers.get("Content-Length", "") or 0) or None
            except (TypeError, ValueError):
                total = None
        done = 0
        with open(target_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=262144):
                fh.write(chunk)
                if progress is not None:
                    done += len(chunk)
                    # A reporting callback must never cost the download.
                    try:
                        progress(done, total)
                    except Exception:  # noqa: BLE001
                        progress = None
        return True, {}

    # Keep the S3 error details when available
    body = ""
    try:
        body = resp.text[:200]
    except Exception:
        pass
    return False, {"status": int(resp.status_code), "body": body}


# ---------------------------------------------------------------------------
# File listing (keyset / cursor pagination)
#
# GET /datasets/{datasetId}/files is keyset-paginated: a `limit` and an opaque
# `after` cursor go in, and an envelope comes out --
#   {datasetId, limit, count, cursor, hasMore, totalNumber, files: [...]}
# where each file summary carries uid, uploaded, sourceDatasetId, size. Follow
# the cursor by passing the returned `cursor` back as `after` while `hasMore`
# is true; listFilesAll does that walk.
#
# getDataset NO LONGER embeds the files array (it returns fileCount instead),
# so this endpoint is the only way to enumerate a dataset's files. Callers
# that used to read dataset["files"] must list here or use fileCount for a
# count. See NDI-matlab#1004 and ndi-cloud-node#142.
# ---------------------------------------------------------------------------

#: Safety cap on the number of keyset pages listFilesAll will fetch before
#: giving up, so a server that never clears hasMore cannot loop forever. With
#: the default limit of 1000 this bounds a walk at 100 million files.
_MAX_FILE_PAGES = 100_000


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def listFiles(
    dataset_id: CloudId,
    *,
    limit: int = 1000,
    after: str = "",
    client: _Client = None,
) -> APIResponse:
    """List one keyset page of files associated with a cloud dataset.

    Retrieves a single keyset-paginated page from
    ``GET /datasets/{datasetId}/files``. To retrieve the complete file list
    across all pages, use :func:`listFilesAll`.

    Args:
        dataset_id: The cloud dataset id.
        limit: Maximum number of files in the page. Default 1000.
        after: Opaque keyset cursor from a prior page's ``cursor`` field.
            Omit (or ``""``) for the first page.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        The page envelope with fields ``datasetId``, ``limit``, ``count``,
        ``cursor``, ``hasMore``, ``totalNumber``, and ``files`` -- a list of
        file summaries, each with ``uid``, ``uploaded``, ``sourceDatasetId``,
        ``size`` and, when one was recorded at upload, ``crc32`` (base64
        big-endian CRC-32; compare with :func:`ndi.fun.file.crc32`). Follow ``cursor`` by passing it back as *after* while
        ``hasMore`` is true.

    MATLAB equivalent: +cloud/+api/+files/listFiles.m
    """
    params: dict[str, Any] = {"limit": limit}
    # The cursor is sent only when set; the first page omits it. (An empty
    # `after` is not a valid cursor, and sending one would ask the server to
    # resume from nowhere.)
    if after:
        params["after"] = after
    return client.get(
        "/datasets/{datasetId}/files",
        params=params,
        datasetId=dataset_id,
    )


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def listFilesAll(
    dataset_id: CloudId,
    *,
    limit: int = 1000,
    check_for_updates: bool = False,
    wait_for_updates: float = 5.0,
    max_update_reads: int = 100,
    client: _Client = None,
) -> APIResponse:
    """List every file in a dataset by following the keyset cursor.

    Walks :func:`listFiles` page by page, following the response envelope's
    ``cursor`` while ``hasMore`` is true, and de-duplicates by ``uid`` so a
    file that reappears across a page boundary (or after a concurrent write)
    is returned exactly once. This is the whole-dataset counterpart to
    :func:`listFiles`; it mirrors
    :func:`~ndi.cloud.api.documents.listDatasetDocumentsAll` and returns an
    :class:`~ndi.cloud.client.APIResponse` wrapping the list of file
    summaries.

    Keyset pagination (a cursor on insertion order) is used instead of
    page/offset: it is O(1) per page at any depth and stable under concurrent
    writes, and it lets an update poll resume from the last cursor to pick up
    files appended while the scan ran.

    Args:
        dataset_id: The cloud dataset id.
        limit: Maximum number of files fetched per page. Default 1000.
        check_for_updates: If true, after the initial full scan re-poll from
            the last cursor to pick up files appended while the scan ran,
            stopping once a poll adds nothing new. Default false.
        wait_for_updates: Seconds to pause before each update re-poll.
            Default 5.
        max_update_reads: Cap on the number of update re-polls, to bound the
            loop. Default 100.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        An :class:`~ndi.cloud.client.APIResponse` whose ``data`` is the list
        of de-duplicated file summaries (``uid``, ``uploaded``,
        ``sourceDatasetId``, ``size``).

    MATLAB equivalent: +cloud/+api/+files/listFilesAll.m
    """
    seen_uids: set[str] = set()
    all_files: list[dict[str, Any]] = []

    def _scan(after: str) -> str:
        """Walk pages from *after* to the last, appending files not already
        seen. Returns the last cursor observed (the resume token)."""
        last_cursor = after
        for _ in range(_MAX_FILE_PAGES):
            page = listFiles(dataset_id, limit=limit, after=after, client=client)
            files = page.get("files", []) if hasattr(page, "get") else []
            for f in files or []:
                uid = f.get("uid", "") if hasattr(f, "get") else ""
                if uid and uid not in seen_uids:
                    seen_uids.add(uid)
                    all_files.append(f)
            cursor = page.get("cursor", "") if hasattr(page, "get") else ""
            if cursor:
                last_cursor = cursor
            has_more = bool(page.get("hasMore", False)) if hasattr(page, "get") else False
            # Advance only when there is a next page AND the cursor actually
            # moved. A server that echoes the same cursor with hasMore=true
            # would otherwise page in place forever.
            if has_more and cursor and cursor != after:
                after = cursor
            else:
                break
        return last_cursor

    last_cursor = _scan("")

    if check_for_updates:
        for _ in range(max_update_reads):
            if wait_for_updates > 0:
                time.sleep(wait_for_updates)
            count_before = len(all_files)
            last_cursor = _scan(last_cursor)
            if len(all_files) == count_before:
                break  # nothing new was added

    return APIResponse(all_files, success=True, status_code=200, url="")


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getFileDetails(
    dataset_id: CloudId,
    file_uid: NonEmptyStr,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """Get detail info (including download URL) for a file.

    The record carries ``crc32`` (base64 big-endian CRC-32 of the content)
    when one was recorded at upload.

    MATLAB equivalent: +cloud/+api/+files/getFileDetails.m
    """
    return client.get(
        "/datasets/{datasetId}/files/{file_uid}/detail",
        datasetId=dataset_id,
        file_uid=file_uid,
    )


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def lookupFiles(
    dataset_id: CloudId,
    file_uids: list[str],
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """Look up the upload state, size and CRC-32 of files by uid.

    ``POST /datasets/{datasetId}/files/lookup``. Tells, for each uid, whether
    the dataset has the file, whether it finished uploading, its size, and
    the CRC-32 recorded at upload, without listing the whole dataset or
    signing any URLs. Use it to decide which files of a document or import
    batch still need uploading, e.g. to resume an interrupted upload.

    The server takes at most :data:`LOOKUP_MAX_UIDS` (5000) uids per call;
    longer lists are split into several calls and the results merged.
    Duplicate uids are looked up once.

    Args:
        dataset_id: The cloud dataset id.
        file_uids: File uids to look up.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        ``{"files": [...], "missing": [...]}``. ``files`` has one dict per uid
        the dataset has a record for, with ``uid``, ``uploaded``, ``size`` and
        ``crc32`` (base64 big-endian CRC-32, or ``None`` when none was
        recorded -- compare ``size`` instead). ``missing`` lists the uids with
        no record.

    A cloud copy matches a local file when it is uploaded and its ``crc32``
    equals :func:`ndi.fun.file.crc32` of the local file.

    MATLAB equivalent: +cloud/+api/+files/lookupFiles.m
    """
    uids = list(dict.fromkeys(u for u in file_uids if u))
    result: dict[str, Any] = {"files": [], "missing": []}
    for start in range(0, len(uids), LOOKUP_MAX_UIDS):
        batch = uids[start : start + LOOKUP_MAX_UIDS]
        page = client.post(
            "/datasets/{datasetId}/files/lookup",
            json={"uids": batch},
            datasetId=dataset_id,
        )
        files = page.get("files", []) if hasattr(page, "get") else []
        missing = page.get("missing", []) if hasattr(page, "get") else []
        result["files"].extend(files or [])
        result["missing"].extend(missing or [])
    return result


# ---------------------------------------------------------------------------
# Signed-URL-set family
#
# The cloud exposes a "signed-URL-set" route that returns a document's uid ->
# pre-signed URL map in one call, cursor-paginated. NDI's own callers hold NDI
# document ids (data.base.id), so the ndi-documents route is the one to use;
# the by-_id route exists for callers who hold the mongo _id.
#
# For an ordinary document that references a handful of files, calling
# getFileDetails per uid is fine. For a file series with many members --
# 28,000 in the lightsheet-pyramid case that motivates this -- that becomes
# one API round trip per member. See NDI-python#262 and NDI-matlab#952.
# ---------------------------------------------------------------------------


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getSignedURLSet(
    dataset_id: CloudId,
    document_id: NonEmptyStr,
    *,
    limit: int = 500,
    cursor: str = "",
    file_series: str = "",
    id_namespace: Literal["cloud", "ndi"] = "cloud",
    client: _Client = None,
) -> dict[str, Any]:
    """GET one page of a document's uid -> signed URL map.

    Returns a dict with fields ``datasetId``, ``documentId``, ``totalCount``,
    ``pageCount``, optionally ``nextCursor``, ``expiresAt``, ``files``
    (a dict mapping file uid to pre-signed download URL, in uid-sorted order)
    and ``fileInfo`` (a list of ``{uid, uploaded, size, crc32}`` for the same
    files; ``crc32`` is ``None`` when none was recorded).

    Args:
        dataset_id: The cloud dataset id.
        document_id: The document id. Namespace controlled by *id_namespace*.
        limit: Per-page limit. Server default 500, cap 1000.
        cursor: Opaque cursor from a prior response's ``nextCursor``.
        file_series: If set, restrict the set to one file series' members.
            A document holding a dual pyramid references several series; a
            viewer wants the level it is showing, not all of them.
        id_namespace: ``"cloud"`` (default) sends the mongo ``_id`` to the
            by-_id route; ``"ndi"`` sends ``data.base.id`` to the
            ndi-documents route. NDI's own callers hold NDI ids and must
            pass ``"ndi"``; passing one as ``"cloud"`` is a 404. See
            NDI-matlab#968.

    MATLAB equivalent: +cloud/+api/+files/getSignedURLSet.m
    """
    if id_namespace == "ndi":
        endpoint = "/datasets/{datasetId}/ndi-documents/{ndiDocumentId}/signed-url-set"
        path_params = {"datasetId": dataset_id, "ndiDocumentId": document_id}
    else:
        endpoint = "/datasets/{datasetId}/documents/{documentId}/signed-url-set"
        path_params = {"datasetId": dataset_id, "documentId": document_id}

    params: dict[str, Any] = {"limit": limit}
    if cursor:
        params["cursor"] = cursor
    if file_series:
        params["fileSeries"] = file_series

    return client.get(endpoint, params=params, **path_params)


class SignedURLSetCursorDidNotAdvance(RuntimeError):
    """The server handed back the same cursor it was given.

    Following it would page in place until ``max_pages`` for no gain. Named
    so a caller can distinguish "the server is looping" from an ordinary
    transport error.
    """


class SignedURLSetMaxPagesReached(RuntimeError):
    """Ran off *max_pages* without a terminating page.

    The partial result is attached as ``.merged`` for inspection.
    """

    def __init__(self, merged: dict[str, Any]):
        super().__init__(
            f"getSignedURLSetAll gave up after {merged.get('pages', 0)} pages "
            "without a terminating page"
        )
        self.merged = merged


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getSignedURLSetAll(
    dataset_id: CloudId,
    document_id: NonEmptyStr,
    *,
    limit: int = 500,
    max_pages: int = 1000,
    file_series: str = "",
    id_namespace: Literal["cloud", "ndi"] = "cloud",
    client: _Client = None,
) -> dict[str, Any]:
    """Walk every page of a document's signed URL set and merge them.

    Calls :func:`getSignedURLSet` repeatedly, following ``nextCursor`` until
    the server signals no more pages, and merges the per-page ``files`` maps
    into a single dict.

    For a document that references a few thousand files this is fine; for the
    much larger lightsheet / spatial-transcriptomics case, the async job
    family (``createSignedURLSetJob`` + ``waitForSignedURLSetJob``) is
    preferred and is tracked separately in the bridge YAML.

    Args:
        dataset_id: The cloud dataset id.
        document_id: The document id.
        limit: Per-page limit forwarded to :func:`getSignedURLSet`.
        max_pages: Safety cap. Raises :class:`SignedURLSetMaxPagesReached`
            if hit.
        file_series: If set, restrict the walk to one file series' members.
        id_namespace: See :func:`getSignedURLSet`.

    Returns:
        Merged dict with ``datasetId``, ``documentId``, ``files``
        (uid -> URL), ``fileInfo`` (``{uid, uploaded, size, crc32}`` dicts
        across pages), ``pageCount`` (total uids across pages), ``pages``
        (number of HTTP calls), ``totalCount`` (server-reported total),
        and ``expiresAt`` (from the last page carrying it).

    Raises:
        SignedURLSetCursorDidNotAdvance: If the server returned a cursor
            equal to the one it was given.
        SignedURLSetMaxPagesReached: If the walk hit *max_pages*.

    MATLAB equivalent: +cloud/+api/+files/getSignedURLSetAll.m
    """
    merged: dict[str, Any] = {
        "datasetId": dataset_id,
        "documentId": document_id,
        "files": {},
        "fileInfo": [],
        "pageCount": 0,
        "totalCount": 0,
        "pages": 0,
    }
    cursor = ""
    walk_started = time.monotonic()
    for _ in range(max_pages):
        page_started = time.monotonic()
        _module_logger.info(
            "getSignedURLSetAll: fetching page %d for document %s (series=%r, "
            "so far %d uids, %.1fs elapsed)",
            merged["pages"] + 1,
            document_id,
            file_series,
            merged["pageCount"],
            page_started - walk_started,
        )
        page = getSignedURLSet(
            dataset_id,
            document_id,
            limit=limit,
            cursor=cursor,
            file_series=file_series,
            id_namespace=id_namespace,
            client=client,
        )
        page_dt = time.monotonic() - page_started
        files = page.get("files", {}) if hasattr(page, "get") else {}
        if isinstance(files, dict):
            merged["files"].update(files)
            merged["pageCount"] += len(files)
        file_info = page.get("fileInfo") if hasattr(page, "get") else None
        if isinstance(file_info, list):
            merged["fileInfo"].extend(file_info)
        total = page.get("totalCount") if hasattr(page, "get") else None
        if isinstance(total, int):
            merged["totalCount"] = total
        expires_at = page.get("expiresAt") if hasattr(page, "get") else None
        if expires_at:
            merged["expiresAt"] = expires_at
        merged["pages"] += 1
        _module_logger.info(
            "getSignedURLSetAll: page %d returned %d uids in %.2fs " "(total so far %d/%d)",
            merged["pages"],
            len(files) if isinstance(files, dict) else 0,
            page_dt,
            merged["pageCount"],
            merged["totalCount"] or -1,
        )

        next_cursor = page.get("nextCursor", "") if hasattr(page, "get") else ""
        if not next_cursor:
            return merged
        if next_cursor == cursor:
            raise SignedURLSetCursorDidNotAdvance(
                f"The signed URL set cursor did not advance after page "
                f"{merged['pages']}. Refusing to page in place."
            )
        cursor = next_cursor

    raise SignedURLSetMaxPagesReached(merged)


# ---------------------------------------------------------------------------
# Signed-URL-set-job family (async)
#
# The paged getSignedURLSetAll walks the /signed-url-set route with cursor
# pagination and takes ~25 s per 500-uid page. For a document with 121k
# members that is 100+ minutes to prime the batch cache. The async job path
# builds the whole uid -> URL map server-side, gzips it to S3, and hands
# back one presigned URL to download the blob:
#
#   createSignedURLSetJob -> POST /.../signed-url-set-jobs           returns jobId
#   waitForSignedURLSetJob -> GET /signed-url-set-jobs/{jobId}       poll to 'ready'
#   getSignedURLSetResult  -> download + parse the gzipped result blob
#
# See NDI-matlab#952, NDI-matlab#1009, NDI-python#206.
# ---------------------------------------------------------------------------

# Terminal states reported by the signed-URL-set job service. Non-terminal
# states are 'queued' and 'running'; the mirror is intentional so callers
# see a consistent poll vocabulary across the bulk-upload and file-tier
# jobs.
_TERMINAL_SIGNED_URL_SET_STATES = ("ready", "failed")


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def createSignedURLSetJob(
    dataset_id: CloudId,
    document_id: NonEmptyStr,
    *,
    file_series: str = "",
    id_namespace: Literal["cloud", "ndi"] = "cloud",
    client: _Client = None,
) -> dict[str, Any]:
    """Kick off an async job that builds a document's signed URL set.

    POSTs to /datasets/{datasetId}/.../signed-url-set-jobs. The server signs
    every file the document references, gzips the resulting UID -> signed
    URL map and writes it to S3, then hands back a job id. Poll with
    :func:`getSignedURLSetJob` (or :func:`waitForSignedURLSetJob`) until the
    job reaches state ``"ready"``, then read the map with
    :func:`getSignedURLSetResult`.

    Preferred over :func:`getSignedURLSetAll` for documents with thousands
    of members: one API call per document instead of one per 500-uid page.

    Args:
        dataset_id: The cloud dataset id.
        document_id: The document id. Namespace controlled by *id_namespace*.
        file_series: If set, restrict the job to one file series' members.
        id_namespace: ``"cloud"`` (default) sends the mongo ``_id`` to the
            by-``_id`` route; ``"ndi"`` sends ``data.base.id`` to the
            ndi-documents route. NDI's own callers hold NDI ids and must
            pass ``"ndi"``; passing one as ``"cloud"`` is a 404. See
            NDI-matlab#968.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        Dict with (at least) ``jobId``, ``datasetId``, ``documentId``,
        ``statusUrl``, ``pollAfterSec``. Pass ``jobId`` to the wait
        helpers below.

    MATLAB equivalent: +cloud/+api/+files/createSignedURLSetJob.m
    """
    if id_namespace == "ndi":
        endpoint = "/datasets/{datasetId}/ndi-documents/{ndiDocumentId}/signed-url-set-jobs"
        path_params = {"datasetId": dataset_id, "ndiDocumentId": document_id}
    else:
        endpoint = "/datasets/{datasetId}/documents/{documentId}/signed-url-set-jobs"
        path_params = {"datasetId": dataset_id, "documentId": document_id}

    # The MATLAB implementation appends fileSeries as a query parameter on
    # the URL; the client's post() takes path params, not query params, so
    # bake it into the endpoint template here.
    if file_series:
        endpoint = endpoint + "?fileSeries={fileSeries}"
        path_params["fileSeries"] = file_series

    # MATLAB posts an empty JSON object rather than a zero-byte body so the
    # gateway does not reject the POST. Mirror that here.
    return client.post(endpoint, json={}, **path_params)


class SignedURLSetJobFailed(RuntimeError):
    """A signed-URL-set job reached state ``"failed"``.

    The ``.status`` attribute carries the last status dict from the server,
    so a caller can inspect the ``error`` field.
    """

    def __init__(self, status: dict[str, Any]):
        err = status.get("error", "") if isinstance(status, dict) else ""
        super().__init__(
            f"signed-URL-set job {status.get('jobId', '?')} failed: {err}"
            if err
            else f"signed-URL-set job {status.get('jobId', '?')} failed"
        )
        self.status = status


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getSignedURLSetJob(
    job_id: NonEmptyStr,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """GET /signed-url-set-jobs/{jobId} -- one poll of a signed-URL-set job.

    Returns a dict with (at least) ``jobId``, ``datasetId``, ``documentId``,
    ``state``, ``createdAt``, ``startedAt``, ``completedAt``,
    ``heartbeatAt``, ``signedCount``, ``totalCount``. When ``state`` is
    ``"ready"`` the payload also carries ``resultUrl`` (a 24 h presigned
    GET for the gzipped JSON blob), ``resultByteSize``, ``expiresAt``, and
    ``filesExpireAt``. When ``state`` is ``"failed"`` it carries
    ``error``. Non-terminal states are ``"queued"`` and ``"running"``.

    MATLAB equivalent: +cloud/+api/+files/getSignedURLSetJob.m
    """
    return client.get("/signed-url-set-jobs/{jobId}", jobId=job_id)


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def waitForSignedURLSetJob(
    job_id: NonEmptyStr,
    *,
    timeout: float = 300.0,
    initial_interval: float = 3.0,
    max_interval: float = 30.0,
    backoff_factor: float = 2.0,
    client: _Client = None,
) -> dict[str, Any]:
    """Poll a signed-URL-set job until it finishes or times out.

    Repeatedly calls :func:`getSignedURLSetJob` at exponentially growing
    intervals until the job reaches a terminal state (``"ready"`` or
    ``"failed"``) or the overall timeout elapses. A transient API failure
    is NOT treated as terminal -- a gateway blip would otherwise be
    mistaken for a dead job, mirroring :func:`waitForBulkUpload` and
    :func:`waitForFileTierJob`.

    Args:
        job_id: The signed-URL-set job identifier from
            :func:`createSignedURLSetJob`.
        timeout: Overall deadline in seconds. Default 300.
        initial_interval: First sleep between polls (s). Default 3.
        max_interval: Cap on the per-poll sleep (s). Default 30.
        backoff_factor: Multiplier applied after each poll. Default 2.

    Returns:
        The last status dict from the server. On timeout, the returned
        dict has ``state='timeout'`` and ``elapsed`` set to the
        wall-clock seconds spent polling.

    MATLAB equivalent: +cloud/+api/+files/waitForSignedURLSetJob.m
    """
    start = time.monotonic()
    interval = initial_interval
    last: Any = None
    poll = 0
    while True:
        elapsed = time.monotonic() - start
        try:
            status = getSignedURLSetJob(job_id, client=client)
            last = status
            state = status.get("state", "") if hasattr(status, "get") else ""
            signed = status.get("signedCount") if hasattr(status, "get") else None
            total = status.get("totalCount") if hasattr(status, "get") else None
            _module_logger.info(
                "waitForSignedURLSetJob: jobId=%s poll #%d state=%r signed=%s/%s "
                "(elapsed %.1fs)",
                job_id,
                poll,
                state,
                signed,
                total,
                elapsed,
            )
            if state in _TERMINAL_SIGNED_URL_SET_STATES:
                return status
        except Exception as exc:
            # A failed poll is not a failed job; ride out gateway blips.
            _module_logger.info(
                "waitForSignedURLSetJob: jobId=%s poll #%d failed (%s: %s); " "will retry",
                job_id,
                poll,
                type(exc).__name__,
                exc,
            )
        poll += 1
        if elapsed + interval > timeout:
            payload: dict[str, Any]
            if last is not None and hasattr(last, "data") and isinstance(last.data, dict):
                payload = dict(last.data)
            elif isinstance(last, dict):
                payload = dict(last)
            else:
                payload = {}
            payload["state"] = "timeout"
            payload["elapsed"] = time.monotonic() - start
            return payload
        time.sleep(interval)
        interval = min(interval * backoff_factor, max_interval)


@validate_call
def getSignedURLSetResult(
    result_url: NonEmptyStr,
    *,
    timeout: int = 120,
) -> dict[str, Any]:
    """Download and parse the blob a ready signed-URL-set job produced.

    A ready job's status carries a ``resultUrl``: a presigned 24 h GET for
    a gzipped JSON body of shape::

        { jobId, datasetId, documentId, generatedAt, fileCount,
          files: {uid: url, ...} }

    This fetches that blob and returns a dict with (at least) the ``files``
    map. Whether the body arrives gzipped or already inflated by the
    transport is decided from the gzip magic number rather than assumed --
    that mirrors the MATLAB implementation and covers both S3 responses
    (raw bytes) and any gateway that auto-inflates on the way through.

    The URL is presigned, so no Authorization header is added; adding one
    makes S3 reject the request.

    Args:
        result_url: The ``resultUrl`` a ready :func:`getSignedURLSetJob`
            response carries.
        timeout: HTTP timeout in seconds for the download. Default 120.

    Returns:
        Dict with (at least) ``files`` (a ``dict[str, str]`` mapping file
        uid to presigned download URL). Also carries ``fileCount``,
        ``generatedAt`` and any other fields the server included, so the
        signer can hand the whole payload back to
        :class:`ndi.cloud.batch_signed_url.BatchSignedUrlLookup` without
        reshaping.

    Raises:
        RuntimeError: If the download failed or the body could not be
            parsed as JSON.

    MATLAB equivalent: +cloud/+api/+files/getSignedURLSetResult.m
    """
    import gzip
    import json

    assert_safe_transfer_url(result_url, what="signed-URL-set result URL")

    resp = _download_session().get(result_url, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(
            f"signed-URL-set result download failed (HTTP {resp.status_code}): "
            f"{resp.text[:200]}"
        )

    raw = resp.content
    # Decide gzip vs. inflated by the magic number rather than the
    # Content-Encoding header, because requests auto-decompresses on some
    # Content-Encoding values and leaves others alone. The MATLAB port
    # takes the same approach for the same reason.
    if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
        try:
            body = gzip.decompress(raw).decode("utf-8")
        except OSError as exc:
            raise RuntimeError(
                f"signed-URL-set result blob could not be decompressed: {exc}"
            ) from exc
    else:
        body = raw.decode("utf-8")

    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"signed-URL-set result blob is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            f"signed-URL-set result blob decoded to a {type(data).__name__}, "
            "expected an object with a 'files' field."
        )

    files = data.get("files")
    if not isinstance(files, dict):
        raise RuntimeError(
            f"signed-URL-set result 'files' arrived as a " f"{type(files).__name__}, not a dict."
        )

    return data


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getFileCollectionUploadURL(
    org_id: NonEmptyStr,
    dataset_id: CloudId,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """Get a presigned URL (and ``jobId``) for bulk file collection upload.

    Returns a dict with keys ``url`` (the pre-signed PUT URL for the zip
    archive) and ``jobId`` (identifier of the server-side extraction
    job).  Pass ``jobId`` to :func:`waitForBulkUpload` -- or to
    :func:`putFiles` with ``wait_for_completion=True`` -- to wait for
    the server to finish extracting the zip before attempting to
    download the extracted files.  ``jobId`` is an empty string for
    older server versions that don't return one.

    MATLAB equivalent: +cloud/+api/+files/getFileCollectionUploadURL.m
    """
    result = client.get(
        "/datasets/{organizationId}/{datasetId}/files/bulk",
        organizationId=org_id,
        datasetId=dataset_id,
    )
    url = result.get("url", "") if hasattr(result, "get") else ""
    job_id = result.get("jobId", "") if hasattr(result, "get") else ""
    return {"url": url, "jobId": job_id}


# ---------------------------------------------------------------------------
# Bulk-upload status / wait helpers
# ---------------------------------------------------------------------------


def _format_server_time(value: datetime) -> str:
    """ISO 8601 UTC with milliseconds and a ``Z``, as the server writes them.

    A naive datetime is taken to already be UTC.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def _parse_server_time(value: Any) -> datetime | None:
    """Parse an ISO 8601 server timestamp as an aware UTC datetime.

    Accepts e.g. ``'2026-11-05T12:34:56.789Z'``, ``'2026-11-05T12:34:56Z'``
    or ``'2026-11-05T12:34:56+00:00'``; a string without an offset is taken
    as UTC.  Returns None for anything else.  Fractional seconds are
    dropped: these times are compared on a scale of minutes, and
    ``datetime.fromisoformat`` on Python 3.10 accepts neither ``Z`` nor
    arbitrary fractional precision.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = re.sub(r"(:\d{2})\.\d+", r"\1", value.strip())
    text = re.sub(r"[zZ]$", "+00:00", text)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _job_state(job: Any) -> str:
    return job.get("state", "") if isinstance(job, dict) else ""


def _first_time(job: Any, fields: tuple[str, ...]) -> datetime | None:
    """The first parseable timestamp among *fields* of *job*, or None."""
    if not isinstance(job, dict):
        return None
    for field in fields:
        parsed = _parse_server_time(job.get(field))
        if parsed is not None:
            return parsed
    return None


def _partition_stale_jobs(
    jobs: list[Any], stale_after: float, now: datetime
) -> tuple[list[Any], list[Any]]:
    """Split active jobs into (live, stale).

    A job is stale when it is ``'queued'`` and its ``createdAt`` is more
    than *stale_after* seconds before *now*.  Jobs in any other state, and
    jobs with a missing or unparseable ``createdAt``, are live.

    MATLAB equivalent: WaitForAllBulkUploads.partitionStaleJobs
    """
    cutoff = now - timedelta(seconds=stale_after)
    live: list[Any] = []
    stale: list[Any] = []
    for job in jobs:
        created = _first_time(job, ("createdAt",))
        if _job_state(job) == "queued" and created is not None and created < cutoff:
            stale.append(job)
        else:
            live.append(job)
    return live, stale


def _jobs_completed_since(jobs: list[Any], since: datetime) -> list[Any]:
    """Keep jobs whose ``completedAt`` (else ``createdAt``) is at or after *since*.

    Jobs with neither timestamp parseable are kept, so an unexpected server
    response errs toward reporting a failure.

    MATLAB equivalent: WaitForAllBulkUploads.jobsCompletedSince
    """
    kept: list[Any] = []
    for job in jobs:
        when = _first_time(job, ("completedAt", "createdAt"))
        if when is None or when >= since:
            kept.append(job)
    return kept


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getBulkUploadStatus(
    job_id: NonEmptyStr,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """GET /bulk-uploads/{jobId} -- Get the state of a bulk file-upload job.

    Returns a dict with fields ``jobId``, ``datasetId``, ``state``,
    ``createdAt``, ``startedAt``, ``completedAt``, ``filesExtracted``,
    ``totalFiles``, ``error``.

    MATLAB equivalent: +cloud/+api/+files/getBulkUploadStatus.m
    """
    return client.get("/bulk-uploads/{jobId}", jobId=job_id)


# Convenience alias matching the MATLAB doc-string label.
bulkUploadsJobInfo = getBulkUploadStatus


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def listActiveBulkUploads(
    dataset_id: CloudId,
    *,
    state: Literal["active", "all", "queued", "extracting", "complete", "failed"] = "active",
    since: datetime | None = None,
    client: _Client = None,
) -> dict[str, Any]:
    """GET /datasets/{datasetId}/bulk-uploads[?state=...&since=...]

    List bulk upload jobs the server is tracking for *dataset_id*.

    Args:
        dataset_id: The cloud dataset ID.
        state: Filter by job state.  One of ``'active'`` (default;
            ``queued + extracting``), ``'all'`` (includes recent
            history), ``'queued'``, ``'extracting'``, ``'complete'``,
            ``'failed'``.
        since: Only return terminal (``'complete'``/``'failed'``) jobs
            whose ``completedAt`` is at or after this time; active jobs
            are always returned.  A naive datetime is taken as UTC.
            Default: no limit.  Servers that predate this filter ignore it.

    Returns:
        Dict with fields ``datasetId`` and ``jobs`` (a list of job
        status dicts; see :func:`getBulkUploadStatus` for fields).

    MATLAB equivalent: +cloud/+api/+files/listActiveBulkUploads.m
    """
    params: dict[str, str] = {"state": state}
    if since is not None:
        params["since"] = _format_server_time(since)
    return client.get(
        "/datasets/{datasetId}/bulk-uploads",
        params=params,
        datasetId=dataset_id,
    )


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def waitForBulkUpload(
    job_id: NonEmptyStr,
    *,
    timeout: float = 60.0,
    initial_interval: float = 1.0,
    max_interval: float = 30.0,
    backoff_factor: float = 2.0,
    client: _Client = None,
) -> dict[str, Any]:
    """Poll a bulk file-upload job until it finishes or times out.

    Repeatedly calls :func:`getBulkUploadStatus` at exponentially
    growing intervals until the job reaches a terminal state
    (``'complete'`` or ``'failed'``) or the overall timeout elapses.

    Returns:
        The last status dict from the server.  On timeout, the
        returned dict has ``state='timeout'`` and ``elapsed`` set to
        the wall-clock seconds spent polling.

    MATLAB equivalent: +cloud/+api/+files/waitForBulkUpload.m
    """
    start = time.monotonic()
    interval = initial_interval
    last: Any = None
    while True:
        elapsed = time.monotonic() - start
        try:
            status = getBulkUploadStatus(job_id, client=client)
            last = status
            state = status.get("state", "") if hasattr(status, "get") else ""
            if state in _TERMINAL_BULK_STATES:
                return status
        except Exception:
            pass
        if elapsed + interval > timeout:
            payload: dict[str, Any]
            if last is not None and hasattr(last, "data") and isinstance(last.data, dict):
                payload = dict(last.data)
            elif isinstance(last, dict):
                payload = dict(last)
            else:
                payload = {}
            payload["state"] = "timeout"
            payload["elapsed"] = time.monotonic() - start
            return payload
        time.sleep(interval)
        interval = min(interval * backoff_factor, max_interval)


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def waitForFileUpload(
    dataset_id: CloudId,
    file_uids: list[str] | str,
    *,
    timeout: float = 120.0,
    initial_interval: float = 1.0,
    max_interval: float = 10.0,
    backoff_factor: float = 2.0,
    client: _Client = None,
) -> dict[str, Any]:
    """Wait until NDI Cloud has recorded single-file uploads.

    A PUT to a signed upload URL returning 200 means S3 has the object; NDI
    Cloud records the upload (``uploaded``) shortly after. This polls
    :func:`lookupFiles` for the uids not yet recorded, with exponential
    backoff, until all are or ``timeout`` seconds pass.

    Returns:
        ``{"state": "complete" | "timeout", "files": [...], "pending": [...],
        "elapsed": seconds}``: the lookup rows of the recorded files (and, on
        timeout, the latest rows of the rest), and the uids still pending.
        Success is ``state == "complete"``.

    MATLAB equivalent: +cloud/+api/+files/waitForFileUpload.m (which returns
    ``[b, answer]``; here ``b`` is ``answer["state"] == "complete"``).
    """
    uids = [file_uids] if isinstance(file_uids, str) else list(file_uids)
    pending = list(dict.fromkeys(str(u) for u in uids))
    done: list[dict[str, Any]] = []
    latest: list[dict[str, Any]] = []
    start = time.monotonic()
    interval = initial_interval
    while pending:
        try:
            result = lookupFiles(dataset_id, pending, client=client)
            rows = result.get("files", []) if hasattr(result, "get") else []
            rows = [r for r in rows or [] if isinstance(r, dict)]
            up = [r for r in rows if r.get("uploaded")]
            latest = [r for r in rows if not r.get("uploaded")]
            done.extend(up)
            recorded = {str(r.get("uid")) for r in up}
            pending = [u for u in pending if u not in recorded]
            if not pending:
                break
        except Exception:  # noqa: BLE001 -- a failed poll is retried until the deadline
            pass
        elapsed = time.monotonic() - start
        if elapsed >= timeout:
            return {"state": "timeout", "files": done + latest, "pending": pending,
                    "elapsed": elapsed}  # fmt: skip
        time.sleep(min(interval, max_interval, timeout - elapsed))
        interval = min(interval * backoff_factor, max_interval)
    return {"state": "complete", "files": done, "pending": [],
            "elapsed": time.monotonic() - start}  # fmt: skip


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def waitForAllBulkUploads(
    dataset_id: CloudId,
    *,
    timeout: float = 300.0,
    initial_interval: float = 1.0,
    max_interval: float = 30.0,
    backoff_factor: float = 2.0,
    require_all_complete: bool = True,
    stale_after: Annotated[float, Field(gt=0)] = 3600.0,
    client: _Client = None,
) -> dict[str, Any]:
    """Wait for every bulk-upload job on a dataset to finish.

    Polls :func:`listActiveBulkUploads` at exponentially growing
    intervals until no active (queued + extracting) bulk-upload jobs
    remain on the dataset or the overall timeout elapses.  Intended for
    use at sync-pipeline boundaries: before inventorying remote state,
    callers should wait for any in-flight extractions so the inventory
    is stable.

    Abandoned uploads: the server creates a job in state ``'queued'`` as
    soon as a client asks for a bulk upload URL, and the job only leaves
    that state when the zip arrives.  If the upload fails or never happens,
    the job stays ``'queued'``, and a naive wait would spend the whole
    timeout on every call for that dataset.  ``'queued'`` jobs created more
    than *stale_after* seconds ago are treated as abandoned: they do not
    count as active and are reported in ``staleJobs``.  ``'extracting'``
    jobs are always waited for, because a large zip is extracted in many
    batches and can take hours; the server fails extractions that stop
    making progress.

    Args:
        dataset_id: The cloud dataset ID.
        timeout: Overall deadline in seconds.  Default 300.
        initial_interval: First sleep between polls (s).  Default 1.
        max_interval: Cap on the per-poll sleep (s).  Default 30.
        backoff_factor: Multiplier applied after each poll.  Default 2.
        require_all_complete: If True, return ``state='failed'`` when a
            job on the dataset failed recently: its ``completedAt`` is no
            more than *stale_after* seconds before this call began, or
            later.  Older failures are history and are ignored.  If False,
            return ``state='complete'`` as soon as the active set drains.
            Default True.
        stale_after: Seconds after which a ``'queued'`` job is treated as
            abandoned (measured from ``createdAt``).  Also sets the window
            for recent failures.  Default 3600 (1 hour).

    Returns:
        Dict describing the final state with fields ``state``
        (``'complete'``, ``'failed'``, ``'timeout'``, or
        ``'unavailable'``), ``jobs`` (active or recent failed jobs),
        ``elapsed`` (wall-clock seconds), and, once a poll has succeeded,
        ``staleJobs`` (``'queued'`` jobs ignored as abandoned).

    MATLAB equivalent: +cloud/+api/+files/waitForAllBulkUploads.m

    Python-specific Notes:
        MATLAB polls ``state='active'`` and, once that drains, queries
        ``state='failed'``.  This port reads both from one
        ``state='all'`` listing per poll.  With *require_all_complete* the
        listing carries ``since`` (the recent-failure cutoff), so the server
        returns active jobs plus terminal jobs completed since then; the
        same cutoff is applied here for servers that predate ``since``,
        whose ``'all'`` returns the last 24 hours instead.
    """
    start = time.monotonic()
    interval = initial_interval
    failed_since = datetime.now(timezone.utc) - timedelta(seconds=stale_after)
    last_jobs: list[dict[str, Any]] = []
    stale_jobs: list[dict[str, Any]] = []
    ever_listed = False
    while True:
        elapsed = time.monotonic() - start
        try:
            if require_all_complete:
                listing = listActiveBulkUploads(
                    dataset_id, state="all", since=failed_since, client=client
                )
            else:
                listing = listActiveBulkUploads(dataset_id, state="active", client=client)
            jobs = listing.get("jobs", []) if hasattr(listing, "get") else []
            all_jobs = list(jobs) if jobs else []
            ever_listed = True

            active_jobs = [j for j in all_jobs if _job_state(j) in _ACTIVE_BULK_STATES]
            live_jobs, stale_jobs = _partition_stale_jobs(
                active_jobs, stale_after, datetime.now(timezone.utc)
            )
            last_jobs = live_jobs

            if not live_jobs:
                failed_jobs = _jobs_completed_since(
                    [j for j in all_jobs if _job_state(j) == "failed"], failed_since
                )
                if require_all_complete and failed_jobs:
                    return {
                        "state": "failed",
                        "jobs": failed_jobs,
                        "elapsed": time.monotonic() - start,
                        "staleJobs": stale_jobs,
                    }
                return {
                    "state": "complete",
                    "jobs": [],
                    "elapsed": time.monotonic() - start,
                    "staleJobs": stale_jobs,
                }
        except Exception as exc:
            # A blip after we have seen the listing work is worth riding out:
            # there may be a real extraction in flight, and abandoning the
            # wait on one failed poll is how a race gets reintroduced.
            #
            # A failure on the FIRST poll is different. Nothing has ever been
            # observed, so the error is not evidence of activity -- it is
            # evidence the wait cannot be performed at all (the endpoint is
            # absent, the credentials do not reach it, the deployment has no
            # bulk-upload service). Sleeping out the whole timeout there buys
            # nothing and costs every caller the full deadline.
            if not ever_listed:
                return {
                    "state": "unavailable",
                    "jobs": [],
                    "elapsed": time.monotonic() - start,
                    "error": str(exc),
                }
        if elapsed + interval > timeout:
            result: dict[str, Any] = {
                "state": "timeout",
                "jobs": last_jobs,
                "elapsed": time.monotonic() - start,
            }
            if ever_listed:
                result["staleJobs"] = stale_jobs
            return result
        time.sleep(interval)
        interval = min(interval * backoff_factor, max_interval)


# ---------------------------------------------------------------------------
# File-tier family
#
# Kick off, poll, wait on, and read back the "move these documents' files to
# storage class X" workflow. See ndi-cloud-node/manuals/file-tier-design.md
# for the full design (warmest-wins shared-UID rule, fencing tokens,
# two-phase thaw semantics, terminal states).
# ---------------------------------------------------------------------------


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def setFileTier(
    dataset_id: CloudId,
    document_ids: list[str] | tuple[str, ...] | str,
    target_tier: str,
    *,
    id_namespace: Literal["auto", "cloud", "ndi"] = "auto",
    client: _Client = None,
) -> dict[str, Any]:
    """POST /datasets/{datasetId}/file-tier-jobs

    Kick off an async job that moves every file referenced by *document_ids*
    to *target_tier*. Documents may be addressed by cloud ``_id`` or NDI id;
    the server infers each selector's namespace unless *id_namespace* forces
    it. Returns the accepted-job envelope with ``jobId``, ``fileCount``,
    ``resolvedDocumentCount``, and ``collateralDocumentIds``. See
    ndi-cloud-node/manuals/file-tier-design.md.

    Args:
        dataset_id: The cloud dataset id.
        document_ids: One document id, a list/tuple of ids, or a mix of
            cloud (24-hex) and NDI ids. Must be non-empty.
        target_tier: Target S3 storage class. One of ``"STANDARD"``,
            ``"STANDARD_IA"``, ``"GLACIER_IR"``, ``"GLACIER"``,
            ``"DEEP_ARCHIVE"``. ``"PSEUDO_COLD"`` is accepted at the wire
            level and used by the server-side non-production test path;
            production stages reject it as ``INVALID_TARGET_TIER``.
        id_namespace: ``"auto"`` (default) lets the server infer each id's
            shape (24-hex → cloud, else NDI). Pass ``"cloud"`` or ``"ndi"``
            to force one interpretation for every selector.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        Dict with ``jobId``, ``fileCount``, ``resolvedDocumentCount``,
        ``collateralDocumentIds``. Pass ``jobId`` to
        :func:`waitForFileTierJob` (or :func:`getFileTierJob` for one poll)
        to follow the job to completion.

    MATLAB equivalent: +cloud/+api/+files/setFileTier.m
    """
    if isinstance(document_ids, str):
        ids: list[str] = [document_ids]
    else:
        ids = [str(d) for d in document_ids]
    if not ids:
        raise ValueError("document_ids must be non-empty")

    selectors: list[dict[str, str]] = []
    for did in ids:
        sel: dict[str, str] = {"id": did}
        if id_namespace != "auto":
            sel["kind"] = id_namespace
        selectors.append(sel)

    payload = {
        "targetTier": target_tier,
        "documentSelectors": selectors,
    }
    return client.post(
        "/datasets/{datasetId}/file-tier-jobs",
        json=payload,
        datasetId=dataset_id,
    )


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getFileTierJob(
    job_id: NonEmptyStr,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """GET /file-tier-jobs/{jobId} -- one poll of an async file-tier job.

    Returns a dict with fields ``jobId``, ``datasetId``, ``state``,
    ``targetTier``, ``fileCount``, ``filesDone``, ``filesFailed``,
    ``perPhaseCounts``, ``errors``, ``createdAt``, ``updatedAt``. Terminal
    states are ``'completed'``, ``'failed'``, and ``'superseded'``. See
    ndi-cloud-node/manuals/file-tier-design.md.

    MATLAB equivalent: +cloud/+api/+files/getFileTierJob.m
    """
    return client.get("/file-tier-jobs/{jobId}", jobId=job_id)


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def waitForFileTierJob(
    job_id: NonEmptyStr,
    *,
    timeout: float = 600.0,
    initial_interval: float = 3.0,
    max_interval: float = 30.0,
    backoff_factor: float = 2.0,
    client: _Client = None,
) -> dict[str, Any]:
    """Poll a file-tier job until it finishes or times out.

    Repeatedly calls :func:`getFileTierJob` at exponentially growing
    intervals until the job reaches a terminal state (``'completed'``,
    ``'failed'``, or ``'superseded'``) or the overall timeout elapses. A
    transient API failure is NOT treated as terminal -- a gateway blip
    would otherwise be mistaken for a dead job.

    Args:
        job_id: The file-tier job identifier from :func:`setFileTier`.
        timeout: Overall deadline in seconds. Default 600 -- tier moves
            fan out to many CopyObject calls; give them room.
        initial_interval: First sleep between polls (s). Default 3.
        max_interval: Cap on the per-poll sleep (s). Default 30.
        backoff_factor: Multiplier applied after each poll. Default 2.

    Returns:
        The last status dict from the server. On timeout, the returned
        dict has ``state='timeout'`` and ``elapsed`` set to the
        wall-clock seconds spent polling. The caller decides success by
        reading ``state`` (``'completed'`` is the only "job did what you
        asked" verdict; ``'failed'`` and ``'superseded'`` are terminal
        non-successes).

    MATLAB equivalent: +cloud/+api/+files/waitForFileTierJob.m
    """
    start = time.monotonic()
    interval = initial_interval
    last: Any = None
    while True:
        elapsed = time.monotonic() - start
        try:
            status = getFileTierJob(job_id, client=client)
            last = status
            state = status.get("state", "") if hasattr(status, "get") else ""
            if state in _TERMINAL_FILE_TIER_STATES:
                return status
        except Exception:
            # A failed poll is not a failed job. The gateway (Lambda 29 s
            # cap) or an in-flight worker restart can drop one read; keep
            # polling until the deadline rather than reporting the job
            # dead on the first blip.
            pass
        if elapsed + interval > timeout:
            payload: dict[str, Any]
            if last is not None and hasattr(last, "data") and isinstance(last.data, dict):
                payload = dict(last.data)
            elif isinstance(last, dict):
                payload = dict(last)
            else:
                payload = {}
            payload["state"] = "timeout"
            payload["elapsed"] = time.monotonic() - start
            return payload
        time.sleep(interval)
        interval = min(interval * backoff_factor, max_interval)


@_auto_client
@validate_call(config=VALIDATE_CONFIG)
def getFileTier(
    dataset_id: CloudId,
    document_id: CloudId,
    *,
    client: _Client = None,
) -> dict[str, Any]:
    """Read the cached files-tier summary for one document.

    Answers "what tier are this document's files on?" from the doc's
    cached ``filesTier`` summary. Backed by
    ``GET /datasets/{d}/documents/{doc}`` via
    :func:`~ndi.cloud.api.documents.getDocument` -- there is no dedicated
    tier-read endpoint because the server keeps a per-doc summary
    alongside the doc, recomputed by the tier worker after every job. See
    ndi-cloud-node/manuals/file-tier-design.md.

    Args:
        dataset_id: The cloud dataset id.
        document_id: The cloud API id of the document.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        Dict with fields:
            ``counts``    - per-tier file-count map (``STANDARD`` |
                            ``STANDARD_IA`` | ``GLACIER_IR`` | ``GLACIER`` |
                            ``DEEP_ARCHIVE`` | ``PSEUDO_COLD`` -> int).
                            Empty dict when the doc has never had a tier
                            operation.
            ``dominant``  - the coldest tier with a non-zero count (the
                            design's ``dominantFileTier`` shorthand). ``""``
                            if no tier state yet.
            ``notes``     - list of divergence notes, e.g. "warmest-wins
                            overruled a freeze because sibling doc needs
                            file warm". Empty when clean.
            ``updatedAt`` - timestamp of the last summary write, or
                            ``None`` until the first tier job runs.
            ``raw``       - the full get-document response, for callers
                            that want the whole doc.

    MATLAB equivalent: +cloud/+api/+files/getFileTier.m
    """
    from . import documents as docs_api

    doc = docs_api.getDocument(dataset_id, document_id, client=client)

    result: dict[str, Any] = {
        "counts": {},
        "dominant": "",
        "notes": [],
        "updatedAt": None,
        "raw": doc,
    }

    summary = doc.get("filesTier") if hasattr(doc, "get") else None
    if isinstance(summary, dict):
        counts = summary.get("counts")
        if isinstance(counts, dict) and counts:
            result["counts"] = dict(counts)
        dominant = summary.get("dominant")
        if dominant:
            result["dominant"] = str(dominant)
        notes = summary.get("notes")
        if notes:
            if isinstance(notes, (list, tuple)):
                result["notes"] = [str(n) for n in notes]
            else:
                result["notes"] = [str(notes)]
        updated_at = summary.get("updatedAt")
        if updated_at:
            result["updatedAt"] = updated_at

    return result
