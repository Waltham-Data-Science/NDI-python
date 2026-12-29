"""
ndi.cloud.download - Download orchestration for NDI Cloud.

MATLAB equivalents: +ndi/+cloud/+download/*.m
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ndi.util import rehydrateJSONNanNull

from .api._validators import assert_safe_transfer_url

if TYPE_CHECKING:
    from .client import CloudClient

logger = logging.getLogger(__name__)


def safeLocalFilename(file_uid: str) -> tuple[str, bool]:
    """Reduce a server-supplied file uid to a filename safe to join locally.

    MATLAB equivalent: ndi.cloud.download.internal.safeLocalFilename

    Values like ``file_uid`` and a document's ``generic_file.filename``
    arrive verbatim from the cloud API and are used to build a local
    destination path.  A value such as ``'../../../.config/startup.py'``
    would let a downloaded dataset write outside the target folder.

    This drops every directory component, keeping only the last one, so
    the result can be joined onto a caller-controlled folder.

    Args:
        file_uid: The server-supplied name or uid.

    Returns:
        ``(safe_filename, is_safe)``.  *is_safe* is False -- and
        *safe_filename* is ``""`` -- when the value yields nothing usable
        (``""``, ``"."`` or ``".."``); callers must skip those rather
        than substitute a name of their own.

    Callers should still assert containment of the joined path as defense
    in depth, which is what :func:`_contained_path` does.
    """
    last = re.split(r"[\\/]", str(file_uid))[-1]
    if not last or last in (".", ".."):
        return "", False
    return last, True


def _contained_path(target_dir: Path, filename: str) -> Path | None:
    """``target_dir / filename``, or None if that escapes *target_dir*.

    :func:`safeLocalFilename` already removes directory components, so
    this second check should never be the one that fires.  It is here
    because the cost of being wrong about that is a write outside the
    dataset folder, and the cost of the check is one ``resolve()``.
    """
    base = Path(target_dir).resolve()
    candidate = (base / filename).resolve()
    if candidate == base or base not in candidate.parents:
        return None
    return candidate


#: Fail a bulk-download ZIP whose total uncompressed bytes exceed the total
#: compressed bytes by more than this factor. Bulk-download payloads are JSON
#: documents -- text, so real ratios sit around 5-15x. Zip bombs need
#: thousands-to-one to be worth crafting, so a ceiling this far above expected
#: catches bombs by orders of magnitude without touching real data. The
#: alternative shapes (member-count cap, per-member size cap, total size cap)
#: all trip on legitimate datasets: real NDI datasets can have thousands of
#: per-epoch documents or multi-GB recording binaries.
_ZIP_MAX_RATIO = 100


class UnexpectedDocumentArchive(ValueError):
    """A document archive arrived in a shape nothing can read.

    Distinct from the transient "the zip is not ready yet" the poll loop
    exists for: retrying this one burns the whole timeout and then reports
    a ``TimeoutError``, which names the symptom rather than the cause.
    """


def _check_zip_ratio(zf: Any) -> None:
    """Pre-flight: reject a ZIP whose declared expansion ratio is implausible.

    Reads ``file_size`` / ``compress_size`` off ``infolist()`` without
    extracting a byte, so a bomb is refused before it can allocate memory.
    """
    total_uncompressed = 0
    total_compressed = 0
    for info in zf.infolist():
        total_uncompressed += info.file_size
        total_compressed += info.compress_size
    if total_compressed == 0:
        return
    ratio = total_uncompressed / total_compressed
    if ratio > _ZIP_MAX_RATIO:
        raise ValueError(
            f"Refusing bulk-download ZIP with implausible compression ratio "
            f"{ratio:.1f}x (uncompressed {total_uncompressed} B / compressed "
            f"{total_compressed} B); ceiling is {_ZIP_MAX_RATIO}x."
        )


def _download_chunk_zip(
    url: str,
    timeout: float = 60.0,
    retry_interval: float = 1.0,
) -> list[dict[str, Any]]:
    """Download and extract a bulk-download ZIP from a presigned S3 URL.

    Mirrors MATLAB's ``downloadDocumentCollection.m`` retry logic:
    polls the URL every *retry_interval* seconds until the ZIP is ready
    or *timeout* is exceeded.

    Args:
        url: Presigned S3 URL for the ZIP.
        timeout: Maximum seconds to wait for the ZIP to become available.
        retry_interval: Seconds between retry attempts.

    Returns:
        List of document dicts extracted from the ZIP.

    Raises:
        TimeoutError: If the ZIP is not ready within *timeout* seconds.
        ValueError: If the ZIP's declared compression ratio exceeds
            :data:`_ZIP_MAX_RATIO`.
    """
    import io
    import time
    import zipfile

    import requests

    # The zip URL is server-supplied too, so it gets the same check as a
    # per-file download URL. Raised rather than warned here: this function
    # returns the documents themselves, so there is no partial result to
    # fall back to.
    assert_safe_transfer_url(url, what="bulk download URL")

    t0 = time.time()
    last_exc: Exception | None = None

    while time.time() - t0 < timeout:
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200:
                # ZIP is ready — extract documents
                zf = zipfile.ZipFile(io.BytesIO(resp.content))
                _check_zip_ratio(zf)
                all_docs: list[dict[str, Any]] = []
                entries = zf.namelist()
                json_entries = [name for name in entries if name.endswith(".json")]
                # An archive with nothing to read is a server-side change, not
                # an empty chunk: refuse it rather than returning short.
                # NDI-matlab f48f2efc6 refuses any archive that is not exactly
                # one file, for the same reason -- a download that quietly
                # comes back with fewer documents than were asked for is the
                # silent-loss shape that cost an afternoon in NDI-matlab#945.
                #
                # This does NOT adopt the "exactly one" rule. Reading every
                # JSON entry, which is what happens below, already handles a
                # chunk the server chose to split across files; refusing it
                # would give up behaviour this side has and MATLAB does not.
                if not json_entries:
                    raise UnexpectedDocumentArchive(
                        "The document archive holds no .json entry "
                        f"(found: {', '.join(entries) or 'nothing'}). Returning no "
                        "documents would look like an empty chunk, so this refuses "
                        "rather than coming back short."
                    )
                ignored = sorted(set(entries) - set(json_entries))
                if ignored:
                    logger.warning(
                        "Ignoring %d non-JSON entr%s in the document archive: %s",
                        len(ignored),
                        "y" if len(ignored) == 1 else "ies",
                        ", ".join(ignored),
                    )
                for name in json_entries:
                    raw_text = zf.read(name).decode("utf-8")
                    raw_text = rehydrateJSONNanNull(raw_text)
                    data = json.loads(raw_text)
                    docs = data if isinstance(data, list) else [data]
                    all_docs.extend(docs)
                return all_docs
        except UnexpectedDocumentArchive:
            # Not a "not ready yet" condition. Retrying burns the whole
            # timeout and then reports a TimeoutError, which names the
            # symptom instead of the cause.
            raise
        except Exception as exc:
            last_exc = exc

        time.sleep(retry_interval)

    msg = f"Download timed out after {timeout:.0f}s"
    if last_exc:
        msg += f": {last_exc}"
    raise TimeoutError(msg)


# The server refuses more document ids than this in one bulk-download
# request: the ids travel in a single SNS message, which is capped at 256 KiB.
MAX_BULK_DOWNLOAD_IDS = 5000


def downloadDocumentCollection(
    dataset_id: str,
    doc_ids: list[str] | None = None,
    chunk_size: int | None = None,
    timeout: float = 60.0,
    retry_interval: float = 1.0,
    progress: Callable[[str], None] | None = None,
    *,
    client: CloudClient | None = None,
) -> list[dict[str, Any]]:
    """Download full documents from the cloud using chunked bulk download.

    Mirrors MATLAB ``ndi.cloud.download.downloadDocumentCollection``:
    splits document IDs into chunks of *chunk_size*,
    requests a bulk-download ZIP for each chunk, and concatenates
    the results.

    Args:
        dataset_id: Cloud dataset ID.
        doc_ids: Specific document IDs to download. If ``None``,
            discovers all document IDs via paginated listing first.
        chunk_size: Number of documents per bulk-download request.
            ``None`` (default) reads the preference
            ``Cloud.Download.Max_Document_Batch_Count``, as MATLAB does.
            Values above the server's per-request limit
            (:data:`MAX_BULK_DOWNLOAD_IDS`) are reduced to that limit.
        timeout: Seconds to wait for each chunk's ZIP to become
            available. Default 60 matches MATLAB.
        retry_interval: Seconds between polling attempts for each
            chunk. Default 1 matches MATLAB.
        progress: Optional callback for status messages.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        List of full document dicts.
    """
    import math

    from .api import documents as docs_api

    trail: list[str] = []

    def _log(msg: str) -> None:
        logger.info(msg)
        trail.append(msg)
        if progress:
            progress(msg)

    # If no IDs given, discover all via paginated summaries
    if doc_ids is None:
        _log("Listing all document IDs...")
        summaries = docs_api.listDatasetDocumentsAll(dataset_id, client=client)
        doc_ids = [
            s.get("_id", s.get("id", "")) for s in summaries.data if s.get("_id", s.get("id", ""))
        ]
        _log(f"Found {len(doc_ids)} documents")

    if not doc_ids:
        return []

    if chunk_size is None:
        from .. import preferences

        chunk_size = int(preferences.get("Cloud.Download.Max_Document_Batch_Count"))
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive (got {chunk_size!r})")
    # A chunk size saved before the default was lowered (10000) would make
    # every chunk of a large dataset fail with a server error.
    chunk_size = min(chunk_size, MAX_BULK_DOWNLOAD_IDS)

    # Split into chunks
    num_chunks = math.ceil(len(doc_ids) / chunk_size)
    all_documents: list[dict[str, Any]] = []

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, len(doc_ids))
        chunk_ids = doc_ids[start:end]

        _log(f"  Processing chunk {i + 1} of {num_chunks} " f"({len(chunk_ids)} documents)...")
        before = len(all_documents)

        # Get presigned URL for this chunk
        try:
            url = docs_api.getBulkDownloadURL(dataset_id, chunk_ids, client=client)
        except Exception as exc:
            _log(f"  Chunk {i + 1}: failed to get download URL: {exc}")
            continue

        if not url:
            _log(f"  Chunk {i + 1}: no download URL returned")
            continue

        # Download and extract the ZIP
        try:
            chunk_docs = _download_chunk_zip(url, timeout, retry_interval)
            all_documents.extend(chunk_docs)
            # asked-for vs got, per chunk: the only place a shortfall can be
            # attributed to a particular chunk rather than noticed in a total.
            shortfall = len(chunk_ids) - (len(all_documents) - before)
            note = f"  ({shortfall} SHORT)" if shortfall else ""
            _log(f"  Chunk {i + 1}: asked {len(chunk_ids)}, " f"extracted {len(chunk_docs)}{note}")
        except TimeoutError as exc:
            _log(f"  Chunk {i + 1}: {exc}")
        except Exception as exc:
            _log(f"  Chunk {i + 1}: extraction failed: {exc}")

    _log(f"Downloaded {len(all_documents)} documents total")

    # Every failure above is logged and skipped, so a chunk that times out or
    # fails to extract silently shortens the result. Nothing downstream checks,
    # and a partial set does not look broken -- it looks like a dataset whose
    # documents refer to documents that do not exist, which is what a caller
    # eventually reports, a long way from here.
    #
    # Compared by count, not by id: doc_ids are the cloud's own identifiers
    # (24-hex ObjectIds from the listing endpoint), while a downloaded
    # document's base.id is an NDI id (33 chars, underscore-separated). They
    # are different id spaces and there is no mapping between them here, so
    # matching one against the other reports every document as missing.
    from .diagnostics import document_set_report

    report = document_set_report(all_documents)
    _log(report)

    if len(all_documents) != len(doc_ids):
        raise RuntimeError(
            f"Document download is incomplete: asked for {len(doc_ids)} "
            f"documents, {len(all_documents)} came back "
            f"({len(doc_ids) - len(all_documents)} short). A partial set "
            f"would otherwise surface later as documents depending on "
            f"documents that were never downloaded.\n\n" + "\n".join(trail)
        )

    return all_documents


def _downloadOneFile(
    dataset_id: str,
    file_uid: str,
    target_dir: Path,
    *,
    client: CloudClient | None = None,
) -> Path | None:
    """Fetch one uid into ``target_dir``; None (with a warning) on failure.

    Split out of downloadFilesForDocument so a document with several files
    can fetch them all: every early return here used to end the whole
    document's download.

    A failure warns rather than raises. One unreachable file should not
    abandon the rest of a dataset, and the caller counts what came back --
    but it must be SAID, because a silently short download looks exactly
    like a dataset that had fewer files.
    """
    # The uid is server-supplied, so it names the local file only after
    # safeLocalFilename has stripped any directory components from it.
    # Decided before the API call: a file that cannot be written anywhere
    # is not worth fetching a download URL for.
    safe_name, is_safe = safeLocalFilename(file_uid)
    out_path = _contained_path(target_dir, safe_name) if is_safe else None
    if out_path is None:
        logger.warning("Refusing unusable file uid %r for dataset %s", file_uid, dataset_id)
        return None

    # Get download URL via file details endpoint
    from .api import files as files_api

    try:
        details = files_api.getFileDetails(dataset_id, file_uid, client=client)
    except Exception as exc:  # noqa: BLE001 - reported as a warning
        logger.warning("No file details for %s in dataset %s: %s", file_uid, dataset_id, exc)
        return None

    url = details.get("downloadUrl", "") if hasattr(details, "get") else ""
    if not url:
        logger.warning("No downloadUrl for %s in dataset %s", file_uid, dataset_id)
        return None
    try:
        assert_safe_transfer_url(url, what="download URL")
    except ValueError as exc:
        logger.warning("Refusing download URL for %s: %s", file_uid, exc)
        return None

    # Through getFile, as MATLAB does, so a dropped connection is retried
    from .api.files import getFile

    err: dict[str, Any] = {}
    if not getFile(url, out_path, error_out=err):
        status = err.get("status")
        logger.warning(
            "Download of %s from dataset %s %s",
            file_uid,
            dataset_id,
            f"returned HTTP {status}" if status else f"failed: {err.get('body', '')}",
        )
        return None
    return out_path


def downloadFilesForDocument(
    dataset_id: str,
    document: dict[str, Any],
    target_dir: Path,
    *,
    client: CloudClient | None = None,
) -> list[Path]:
    """Download every binary file a document records.

    EVERY file. This read a single top-level ``document["file_uid"]`` and
    returned empty when there was none -- which is the ordinary case, since
    a document records its files in ``files.file_info(j).locations(k).uid``.
    So a normal document downloaded nothing at all, and a document with two
    files could never have fetched more than one. MATLAB has enumerated
    them properly all along, in getFileUidsFromDocuments.

    Args:
        dataset_id: Cloud dataset ID.
        document: ndi_document dict, or an ndi_document.
        target_dir: Directory to save downloaded files.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        List of paths to downloaded files, in the order the document
        records them.
    """
    from .internal import getFileUidsFromDocuments

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[Path] = []
    for file_uid in getFileUidsFromDocuments([document]):
        path = _downloadOneFile(dataset_id, file_uid, target_dir, client=client)
        if path is not None:
            downloaded.append(path)
    return downloaded


def downloadDatasetFiles(
    dataset_id: str,
    documents: list[dict[str, Any]],
    target_dir: Path,
    *,
    client: CloudClient | None = None,
) -> dict[str, Any]:
    """Download binary files for a batch of documents.

    MATLAB equivalent: downloadDataset.m file-download loop.

    Returns:
        Report with ``downloaded``, ``failed`` counts.
    """
    from .internal import getFileUidsFromDocuments

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"downloaded": 0, "failed": 0, "errors": []}

    for doc in documents:
        # Counted in FILES, not documents. "failed" was the number of
        # documents whose download raised -- and per-file failures do not
        # raise, they warn -- so a document that fetched none of its four
        # files still reported zero failures. A caller reading this report
        # to decide whether the download was complete was told yes.
        wanted = len(getFileUidsFromDocuments([doc]))
        try:
            paths = downloadFilesForDocument(dataset_id, doc, target_dir, client=client)
        except Exception as exc:  # noqa: BLE001 - one document must not end the pass
            report["failed"] += wanted
            report["errors"].append(str(exc))
            continue
        report["downloaded"] += len(paths)
        report["failed"] += wanted - len(paths)

    return report


def jsons2documents(
    doc_jsons: list[dict[str, Any]],
) -> list[Any]:
    """Convert a list of raw JSON dicts into ndi.ndi_document objects.

    MATLAB equivalent: downloadDataset.m conversion step.

    Raises a warning if any documents fail to convert, listing the
    document IDs and error messages for each failure.
    """
    from ndi.document import ndi_document

    documents = []
    failures: list[tuple[str, str]] = []
    for dj in doc_jsons:
        try:
            documents.append(ndi_document(dj))
        except Exception as exc:
            doc_id = (
                dj.get("base", {}).get("id", "<unknown>") if isinstance(dj, dict) else "<invalid>"
            )
            failures.append((doc_id, str(exc)))
    if failures:
        failure_details = "\n".join(f"  - {doc_id}: {err}" for doc_id, err in failures[:20])
        extra = f"\n  ... and {len(failures) - 20} more" if len(failures) > 20 else ""
        warnings.warn(
            f"Failed to convert {len(failures)} of {len(doc_jsons)} "
            f"documents from JSON to ndi_document:\n{failure_details}{extra}",
            stacklevel=2,
        )
    return documents


def downloadGenericFiles(
    ndi_dataset: Any,
    ndi_document_ids: list[str],
    target_folder: str | Path,
    *,
    verbose: bool = True,
    zip_result: bool = False,
    naming_strategy: str = "original",
    client: CloudClient | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Download generic_file documents from cloud to a folder with extensions.

    MATLAB equivalent: ``ndi.cloud.download.downloadGenericFiles``

    Identifies ``generic_file`` documents among the specified NDI document
    IDs and their dependencies, downloads their associated data files to
    *target_folder* using their original filenames (including extensions).

    Args:
        ndi_dataset: The local NDI dataset (or session) object.
        ndi_document_ids: NDI document IDs to download.
        target_folder: Destination folder for the files.
        verbose: Print progress messages.
        zip_result: If True, zip the downloaded files.
        naming_strategy: One of ``'original'``, ``'id'``, ``'id_original'``.
        client: Authenticated cloud client (auto-created if omitted).

    Returns:
        Tuple of ``(success, error_message, report)`` where *report*
        contains ``downloaded_filenames`` and optionally ``zip_file``.
    """
    from .api import files as files_api
    from .api.files import getFile
    from .internal import getCloudDatasetIdForLocalDataset

    target = Path(target_folder)
    target.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"downloaded_filenames": [], "zip_file": ""}

    if not ndi_document_ids:
        if verbose:
            print("No NDI document IDs provided.")
        return True, "", report

    try:
        # Resolve cloud dataset ID
        cloud_dataset_id, _ = getCloudDatasetIdForLocalDataset(ndi_dataset, client=client)
        if not cloud_dataset_id:
            return False, "ndi_dataset is not linked to an NDI cloud dataset", report

        # Get documents from the local database
        from ndi.query import ndi_query

        all_docs = []
        for doc_id in ndi_document_ids:
            q = ndi_query("base.id", "exact_string", doc_id, "")
            results = (
                ndi_dataset.database_search(q) if hasattr(ndi_dataset, "database_search") else []
            )
            all_docs.extend(results)

        if not all_docs:
            if verbose:
                print("No matching documents found in the dataset.")
            return True, "", report

        # Filter for generic_file documents
        generic_docs = []
        for doc in all_docs:
            props = doc.document_properties if hasattr(doc, "document_properties") else doc
            if isinstance(props, dict) and "generic_file" in props:
                generic_docs.append(doc)

        if not generic_docs:
            if verbose:
                print("No generic_file documents found.")
            return True, "", report

        # Build download list
        download_list: list[dict[str, str]] = []
        for doc in generic_docs:
            props = doc.document_properties if hasattr(doc, "document_properties") else doc
            if not isinstance(props, dict):
                continue
            files_info = props.get("files", {}).get("file_info", [])
            if isinstance(files_info, dict):
                files_info = [files_info]
            generic_file = props.get("generic_file", {})
            original_filename = generic_file.get("filename", "")
            doc_id = props.get("base", {}).get("id", "")

            for fi in files_info:
                locations = fi.get("locations", [])
                if isinstance(locations, dict):
                    locations = [locations]
                if locations:
                    uid = locations[0].get("uid", "")
                    if not uid:
                        continue

                    import os

                    name_part, ext_part = os.path.splitext(original_filename)
                    if not name_part:
                        name_part, ext_part = os.path.splitext(fi.get("name", ""))

                    # A generic_file that was a directory is stored zipped, and
                    # a directory name carries no extension -- so the file
                    # arrives named for the folder with nothing to say it is an
                    # archive. The stored location does say so.
                    if not ext_part and ".zip" in str(locations[0].get("location", "")):
                        ext_part = ".zip"

                    if naming_strategy == "id":
                        filename = f"{doc_id}{ext_part}"
                    elif naming_strategy == "id_original":
                        filename = f"{doc_id}_{name_part}{ext_part}"
                    else:  # "original"
                        filename = f"{name_part}{ext_part}"

                    # name_part comes from the document's own
                    # generic_file.filename, which the server supplies --
                    # so "../../startup.py" reaches here as a filename.
                    filename, is_safe = safeLocalFilename(filename)
                    if not is_safe:
                        logger.warning("Skipping file with unusable name (UID: %s)", uid)
                        continue

                    download_list.append({"uid": uid, "filename": filename})

        if not download_list:
            if verbose:
                print("No files associated with these documents.")
            return True, "", report

        # Download files
        if verbose:
            print(f"Downloading {len(download_list)} files to {target}...")

        for i, item in enumerate(download_list):
            uid = item["uid"]
            filename = item["filename"]
            target_path = _contained_path(target, filename)
            if target_path is None:
                logger.warning("Refusing unsafe filename %r (UID: %s)", filename, uid)
                continue

            if verbose:
                print(f"  [{i + 1}/{len(download_list)}] Downloading {filename} (UID: {uid})...")

            try:
                details = files_api.getFileDetails(cloud_dataset_id, uid, client=client)
                url = details.get("downloadUrl", "") if hasattr(details, "get") else ""
                if not url:
                    logger.warning("No download URL for file %s (UID: %s)", filename, uid)
                    continue
                try:
                    assert_safe_transfer_url(url, what="download URL")
                except ValueError as exc:
                    logger.warning("Refusing download URL for %s (UID: %s): %s", filename, uid, exc)
                    continue

                # Through getFile, as MATLAB does, so a dropped connection is
                # retried. getFile logs the reason for a failure.
                if getFile(url, target_path, timeout=300):
                    report["downloaded_filenames"].append(filename)
                else:
                    logger.warning("Failed to download file %s (UID: %s)", filename, uid)
            except Exception as exc:
                logger.warning("Failed to download file %s: %s", filename, exc)

        # Optional zip
        if zip_result and report["downloaded_filenames"]:
            import zipfile as _zipfile

            zip_name = target / "exported_generic_files.zip"
            with _zipfile.ZipFile(zip_name, "w", _zipfile.ZIP_DEFLATED) as zf:
                for fname in report["downloaded_filenames"]:
                    zf.write(target / fname, fname)
            report["zip_file"] = str(zip_name)
            if verbose:
                print(f"Zip complete: {zip_name}")

    except Exception as exc:
        return False, str(exc), report

    return True, "", report


def structsToNdiDocuments(
    ndi_document_structs: list[dict[str, Any]],
) -> list[Any]:
    """Convert downloaded NDI document structures to ndi.ndi_document objects.

    MATLAB equivalent: ``ndi.cloud.download.internal.structsToNdiDocuments``

    This is equivalent to :func:`jsons2documents` but named to match
    the MATLAB function.

    Args:
        ndi_document_structs: List of document property dicts.

    Returns:
        List of :class:`ndi.ndi_document` objects.
    """
    return jsons2documents(ndi_document_structs)
