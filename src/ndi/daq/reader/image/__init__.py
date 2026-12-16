"""
ndi.daq.reader.image - abstract reader for image-series acquisition.

An image reader returns FRAMES on a pixel grid (2-photon / widefield movies,
z-stacks, histology or slide scans), not (sample x channel) columns. It is the
imaging peer of :class:`ndi.daq.reader.mfdaq.ndi_daq_reader_mfdaq`.

This class is abstract in the same sense as MATLAB's: it fixes the frame API
and the metadata shape, and leaves the actual format reading to a subclass.
The only concrete subclass here is
:class:`ndi.daq.reader.image.ndr.ndi_daq_reader_image_ndr`, which forwards to
an NDR-python reader.

What is NOT abstract is the ingested side. An ingested image epoch is a
``daqreader_image_epochdata_ingested`` document whose frames are stored in
binary files of the document, and reading those back is the same whatever
format the frames came from, so it is implemented here (``*_ingested``
methods), as it is in MATLAB. The frames are stored in one of two layouts:

``frames.bin``
    Every frame of the epoch in one flat file (documents made before segments
    existed, or with a segment size of 0).
``frames_seg.bin_1``, ``frames_seg.bin_2``, ...
    SEGMENTS: runs of consecutive frames, each in its own file of about 50 MB
    before compression, compressed with the codec the header names
    (``'raw'`` or ``'blosc-zstd'``). Reading a few frames of a long epoch
    opens -- and, for a cloud dataset, downloads -- only the segments that
    hold them.

Either way the bytes are the pixel values in ``data_type``, little-endian,
column-major (Fortran order) over Y, X, C, Z, T.

MATLAB equivalent: src/ndi/+ndi/+daq/+reader/image.m
"""

from __future__ import annotations

import math
import os
import tempfile
import warnings
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, validate_call

from ...reader_base import ndi_daq_reader

__all__ = [
    "ndi_daq_reader_image",
    "emptymetadata",
    "bytesPerFrame",
    "bytesPerElement",
    "framesPerSegment",
    "segmentFrames",
    "segmentFileName",
    "isSegmented",
    "usableCodec",
    "encodeSegment",
    "decodeSegment",
    "writeSegment",
    "readDocumentFile",
    "shapeFrames",
]

#: The codecs a segment file can be written with.
SegmentCodec = Literal["raw", "blosc-zstd"]

#: MATLAB numeric class name -> bytes per element. 'logical' and 'char' are
#: accepted because MATLAB's bytesPerElement accepts them.
_BYTES_PER_ELEMENT = {
    "uint8": 1,
    "int8": 1,
    "logical": 1,
    "uint16": 2,
    "int16": 2,
    "char": 2,
    "uint32": 4,
    "int32": 4,
    "single": 4,
    "uint64": 8,
    "int64": 8,
    "double": 8,
}

#: MATLAB numeric class name -> little-endian NumPy dtype of the stored bytes.
_NUMPY_DTYPE = {
    "uint8": "<u1",
    "int8": "<i1",
    "uint16": "<u2",
    "int16": "<i2",
    "uint32": "<u4",
    "int32": "<i4",
    "single": "<f4",
    "uint64": "<u8",
    "int64": "<i8",
    "double": "<f8",
}


def _numpy_dtype(dataType: str) -> np.dtype:  # noqa: N803
    """The little-endian NumPy dtype for a MATLAB numeric class name."""
    try:
        return np.dtype(_NUMPY_DTYPE[str(dataType).lower()])
    except KeyError:
        raise ValueError(f"Unknown image data type '{dataType}'.") from None


def emptymetadata() -> dict[str, Any]:
    """Return the standardized image-metadata struct with default (unknown) values.

    Every field is at its "unknown" default: ``israster=False``,
    ``bidirectional=False``, and NaN for each timing/geometry value. This
    mirrors ``ndr.reader.base.emptyimagemetadata`` on the NDR side, so the NDI
    and NDR structs share the same fields. ALL TIME FIELDS ARE IN SECONDS.

    MATLAB equivalent: ndi.daq.reader.image.emptymetadata (static).
    """
    nan = float("nan")
    return {
        "israster": False,
        "frame_period": nan,
        "line_period": nan,
        "dwell_time": nan,
        "lines_per_frame": nan,
        "pixels_per_line": nan,
        "bidirectional": False,
    }


@validate_call
def bytesPerElement(dataType: str) -> int:  # noqa: N803
    """Size in bytes of one element of a numeric class.

    ``dataType`` is a MATLAB numeric class name such as ``'uint16'``;
    ``'logical'`` and ``'char'`` are also accepted.

    MATLAB equivalent: ndi.daq.reader.image.bytesPerElement (static).
    """
    try:
        return _BYTES_PER_ELEMENT[dataType.lower()]
    except KeyError:
        raise ValueError(f"Unknown image data type '{dataType}'.") from None


@validate_call
def bytesPerFrame(dimensionSize: list[float], dataType: str) -> int:  # noqa: N803
    """Size in bytes of one frame (timepoint) of image data.

    ``dimensionSize`` is the ``[Y X C Z T]`` extent of the data and
    ``dataType`` is its numeric class (e.g. ``'uint16'``). One frame is one
    timepoint: all of its channels and planes, ``Y*X*C*Z`` elements. Extents
    that are missing or 0 count as 1.

    MATLAB equivalent: ndi.daq.reader.image.bytesPerFrame (static).
    """
    extent = [1, 1, 1, 1]
    for i, v in enumerate(dimensionSize[:4]):
        extent[i] = int(v) if v >= 1 else 1
    return math.prod(extent) * bytesPerElement(dataType)


@validate_call
def framesPerSegment(bytesPerFrame: float, segmentBytes: float) -> int:  # noqa: N803
    """How many frames go in one ingested segment file.

    The largest whole number of frames of ``bytesPerFrame`` bytes that fits in
    ``segmentBytes`` bytes, and at least 1: a frame bigger than
    ``segmentBytes`` gets a segment to itself.

    Example: 512 x 512 uint16 frames in 50 MB segments::

        framesPerSegment(512 * 512 * 2, 50e6)  # 95

    MATLAB equivalent: ndi.daq.reader.image.framesPerSegment (static).
    """
    if bytesPerFrame <= 0 or segmentBytes <= 0:
        raise ValueError("bytesPerFrame and segmentBytes must be positive.")
    return max(1, int(segmentBytes // bytesPerFrame))


@validate_call
def segmentFrames(
    segment: int, framesPerSegment: int, numFrames: int  # noqa: N803
) -> tuple[int, int]:
    """The first and last frame held by an ingested segment.

    Segment number ``segment`` (counted from 1, as in the file names) of an
    epoch of ``numFrames`` frames holds frames ``f0`` through ``f1``. Every
    segment holds ``framesPerSegment`` frames except the last, which holds
    what is left.

    Python-specific Notes:
        ``f0`` and ``f1`` are 0-based frame indices, both inclusive, like
        every other frame index in NDI-python; MATLAB returns the same frames
        numbered from 1. The segment number itself counts from 1 in both
        languages, because it is part of the file name.

    MATLAB equivalent: ndi.daq.reader.image.segmentFrames (static).
    """
    if segment < 1 or framesPerSegment < 1 or numFrames < 0:
        raise ValueError(
            "segment and framesPerSegment must be positive and numFrames must not be negative."
        )
    f0 = (segment - 1) * framesPerSegment
    f1 = min(segment * framesPerSegment, numFrames) - 1
    if f0 >= numFrames:
        raise ValueError(
            f"There is no segment {segment} in an epoch of {numFrames} frames "
            f"at {framesPerSegment} frames per segment."
        )
    return f0, f1


@validate_call
def segmentFileName(segment: int) -> str:
    """The document file name of an ingested segment.

    Returns ``'frames_seg.bin_1'`` for segment 1, and so on. Segments are
    counted from 1 in both languages: the number is part of a file name that
    MATLAB and Python must agree on.

    MATLAB equivalent: ndi.daq.reader.image.segmentFileName (static).
    """
    if segment < 1:
        raise ValueError("segment must be a positive integer.")
    return f"frames_seg.bin_{segment}"


def isSegmented(header: dict[str, Any]) -> bool:
    """Does an ingested image header describe segment files?

    ``header`` is the ``daqreader_image_epochdata_ingested`` structure of an
    ingested document. True if the frames are stored in segment files, and
    False if they are all in one ``frames.bin`` (documents made before
    segments existed, or with a segment size of 0).

    MATLAB equivalent: ndi.daq.reader.image.isSegmented (static).
    """
    fps = header.get("frames_per_segment") if isinstance(header, dict) else None
    if fps is None or isinstance(fps, (list, str)):
        return False
    try:
        return float(fps) > 0
    except (TypeError, ValueError):
        return False


def _blosc():
    """The numcodecs Blosc class, imported on first use.

    NDR-python has no ``ndr.format.blosc`` mirror by design -- its bridge says
    Python callers use ``numcodecs`` directly -- and numcodecs comes in with
    the ``ndr[formats]`` dependency.
    """
    try:
        from numcodecs import Blosc
    except ImportError as exc:  # pragma: no cover - numcodecs is a dependency
        raise ImportError(
            "Reading or writing 'blosc-zstd' image segments needs the numcodecs "
            "package (pip install numcodecs)."
        ) from exc
    return Blosc


def usableCodec(codec: SegmentCodec, dataType: str) -> str:  # noqa: N803
    """The codec that can actually be used to write segments.

    Returns ``codec`` if segments of class ``dataType`` can be compressed with
    it on this computer. If ``codec`` is ``'blosc-zstd'`` and a trial
    compression fails, a warning is given and ``'raw'`` is returned, so an
    ingestion is not stopped by a missing compressor.

    MATLAB equivalent: ndi.daq.reader.image.usableCodec (static).
    """
    if codec not in ("raw", "blosc-zstd"):
        raise ValueError("codec must be 'raw' or 'blosc-zstd'.")
    if codec == "raw":
        return codec
    try:
        trial = np.zeros(16, dtype=_numpy_dtype(dataType))
        back = decodeSegment(encodeSegment(trial, codec), dataType, codec)
        if not np.array_equal(back, trial):
            raise ValueError("a trial segment did not survive the round trip")
    except Exception as exc:  # noqa: BLE001 - any failure means "store raw"
        warnings.warn(
            "Image frames will be stored without compression because the "
            f"'{codec}' codec could not be used: {exc}",
            stacklevel=2,
        )
        return "raw"
    return codec


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def encodeSegment(frames: np.ndarray, codec: SegmentCodec) -> bytes:
    """Turn frames into the bytes of an ingested segment file.

    ``frames`` is a numeric array in ``[Y X C Z T]`` order. For ``codec``
    ``'raw'`` the result is the elements of ``frames`` in column-major
    (Fortran) order, little-endian; for ``'blosc-zstd'`` it is one Blosc v1
    container of those bytes (Zstd with byte shuffle, the container Zarr v2
    writes for the blosc compressor).

    MATLAB equivalent: ndi.daq.reader.image.encodeSegment (static).
    """
    if frames.dtype.kind not in "iuf":
        raise TypeError("FRAMES must be a numeric array.")
    le = frames.astype(frames.dtype.newbyteorder("<"), copy=False)
    raw = le.tobytes(order="F")
    if codec == "raw":
        return raw
    Blosc = _blosc()  # noqa: N806
    # Handing blosc a typed array sets its typesize to the element size, which
    # is what the byte shuffle works on.
    codec_obj = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    return bytes(codec_obj.encode(np.frombuffer(raw, dtype=le.dtype)))


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def decodeSegment(
    data: bytes | bytearray | np.ndarray, dataType: str, codec: SegmentCodec  # noqa: N803
) -> np.ndarray:
    """Turn the bytes of an ingested segment file back into data.

    The reverse of :func:`encodeSegment`. Returns a 1-D array of class
    ``dataType``; shape it with :func:`shapeFrames`.

    MATLAB equivalent: ndi.daq.reader.image.decodeSegment (static).
    """
    buf = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
    if codec == "blosc-zstd":
        Blosc = _blosc()  # noqa: N806
        buf = bytes(Blosc().decode(buf))
    dtype = _numpy_dtype(dataType)
    if len(buf) % dtype.itemsize:
        raise ValueError(
            f"The stored image data ({len(buf)} bytes) are not a whole number of "
            f"'{dataType}' elements."
        )
    return np.frombuffer(buf, dtype=dtype)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def writeSegment(frames: np.ndarray, dataType: str, codec: SegmentCodec) -> str:  # noqa: N803
    """Write frames to a new temporary segment file.

    Writes ``frames``, as class ``dataType``, to a new temporary file with
    ``codec`` (``'raw'`` or ``'blosc-zstd'``) and returns its full path.

    MATLAB equivalent: ndi.daq.reader.image.writeSegment (static).
    """
    data = encodeSegment(np.asarray(frames).astype(_numpy_dtype(dataType), copy=False), codec)
    fd, filename = tempfile.mkstemp(prefix="ndi_image_segment_", suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return filename


def readDocumentFile(
    S: Any, d: Any, name: str, dataType: str, codec: SegmentCodec  # noqa: N803
) -> np.ndarray:
    """Read one binary file of an ingested image document.

    Reads the whole file ``name`` of the ndi_document ``d`` in the session or
    dataset ``S`` and returns its contents as a 1-D array of class
    ``dataType``, undoing ``codec`` (``'raw'`` or ``'blosc-zstd'``).

    MATLAB equivalent: ndi.daq.reader.image.readDocumentFile (static).
    """
    binobj = S.database_openbinarydoc(d, name)
    try:
        data = binobj.read()
    finally:
        S.database_closebinarydoc(binobj)
    return decodeSegment(data, dataType, codec)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def shapeFrames(
    data: np.ndarray, dimensionSize: list[float], numFrames: int  # noqa: N803
) -> np.ndarray:
    """Shape a 1-D array of pixel data into ``[Y X C Z T]`` frames.

    ``data`` holds ``numFrames`` whole frames in column-major order and
    ``dimensionSize`` is the ``[Y X C Z T]`` extent of the epoch. The result
    is ``(Y, X, C, P, numFrames)``, where P, the number of planes in one
    frame, is worked out from the amount of data.

    MATLAB equivalent: ndi.daq.reader.image.shapeFrames (static).
    """
    if numFrames < 0:
        raise ValueError("numFrames must not be negative.")
    extent = [1, 1, 1]
    for i, v in enumerate(dimensionSize[:3]):
        extent[i] = int(v)
    data = np.asarray(data).reshape(-1)
    if numFrames == 0 or data.size == 0:
        return np.zeros((*extent, 1, 0), dtype=data.dtype)
    per_plane = math.prod(extent) * numFrames
    planes, rem = divmod(data.size, per_plane) if per_plane else (0, 1)
    if planes < 1 or rem:
        raise ValueError(
            f"The stored image data ({data.size} elements) do not hold "
            f"{numFrames} frames of size {extent}."
        )
    return data.reshape((*extent, planes, numFrames), order="F")


class ndi_daq_reader_image(ndi_daq_reader):
    """Abstract image-series DAQ reader.

    Subclasses implement the live frame methods:
    :meth:`numframes`, :meth:`framesize`, :meth:`datatype`,
    :meth:`frametimes` and :meth:`readframes`.

    The ``*_ingested`` methods read the same things back from an ingested
    epoch document and are implemented here.

    Frame indices are 0-based here, unlike MATLAB's 1-based ``frameind``.
    That follows the rest of NDI-python (see ``ndi_daq_system_mfdaq``, whose
    sample indices are 0-based for the same reason) rather than MATLAB.
    ``select_c`` and ``select_z`` are 0-based for the same reason.
    """

    NDI_DAQREADER_CLASS = "ndi.daq.reader.image"

    # MATLAB's static methods, reachable from the class as they are there
    # (ndi.daq.reader.image.framesPerSegment(...)).
    emptymetadata = staticmethod(emptymetadata)
    bytesPerFrame = staticmethod(bytesPerFrame)
    bytesPerElement = staticmethod(bytesPerElement)
    framesPerSegment = staticmethod(framesPerSegment)
    segmentFrames = staticmethod(segmentFrames)
    segmentFileName = staticmethod(segmentFileName)
    isSegmented = staticmethod(isSegmented)
    usableCodec = staticmethod(usableCodec)
    encodeSegment = staticmethod(encodeSegment)
    decodeSegment = staticmethod(decodeSegment)
    writeSegment = staticmethod(writeSegment)
    readDocumentFile = staticmethod(readDocumentFile)
    shapeFrames = staticmethod(shapeFrames)

    # --- live frame API (abstract; concrete readers must override) --------

    def numframes(self, epochfiles: list[str]) -> int:
        """Number of frames (timepoints) in an image epoch.

        A frame is one timepoint. Multiple colour channels of one timepoint
        count once -- they are the C axis of :meth:`readframes`, not separate
        frames.
        """
        raise NotImplementedError("numframes must be implemented by a subclass")

    def framesize(self, epochfiles: list[str]) -> list[int]:
        """``[Y X C Z T]`` extent of the epoch, without reading pixels.

        ``framesize()[4]`` equals :meth:`numframes`.
        """
        raise NotImplementedError("framesize must be implemented by a subclass")

    def dimensionorder(self, epochfiles: list[str]) -> str:
        """Dimension order of the array returned by :meth:`readframes` (``'YXCZT'``)."""
        return "YXCZT"

    def datatype(self, epochfiles: list[str]) -> str:
        """Underlying numeric type of the image data (e.g. ``'uint16'``)."""
        raise NotImplementedError("datatype must be implemented by a subclass")

    def frametimes(self, epochfiles: list[str], frameind: list[int] | None = None) -> Any:
        """Per-frame times, in the units of the epoch clock."""
        raise NotImplementedError("frametimes must be implemented by a subclass")

    def readframes(
        self,
        epochfiles: list[str],
        frameind: list[int] | None = None,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> Any:
        """Read image frames, returned in ``YXCZT`` order.

        ``select_c`` and ``select_z`` subset the channel and plane axes;
        ``None`` means all.
        """
        raise NotImplementedError("readframes must be implemented by a subclass")

    def getchannelsepoch(self, epochfiles: list[str]) -> list[dict[str, Any]]:
        """Channels the reader exposes for the epoch.

        Default: a single ``image`` channel named ``image1``, however many
        colour channels the data carry; colour rides on the C axis of
        :meth:`readframes`. Concrete readers may override.
        """
        return [{"name": "image1", "type": "image", "time_channel": None}]

    def metadata(self, epochfiles: list[str]) -> dict[str, Any]:
        """Standardized image-acquisition metadata, times in SECONDS.

        The base class reports nothing known; see :func:`emptymetadata` for
        the field list.
        """
        return emptymetadata()

    # --- ingestion ---------------------------------------------------------

    def ingest_epochfiles(
        self,
        epochfiles: list[str],
        epoch_id: str,
        SegmentBytes: float | None = None,  # noqa: N803
        Codec: SegmentCodec | None = None,  # noqa: N803
    ) -> Any:
        """Create a document with the ingested image data for an epoch.

        Creates an ndi_document of type ``daqreader_image_epochdata_ingested``
        that stores the image frames plus a small queryable header (dimension
        order/size, data type, number of frames, frame times, clock type) and
        the epoch clock / t0_t1 of the base ``daqreader_epochdata_ingested``.
        The document is NOT added to any database.

        The frames are stored in SEGMENTS, each a run of consecutive frames in
        its own file (``frames_seg.bin_1``, ``frames_seg.bin_2``, ...), so
        that reading a few frames of a long epoch needs only the segments that
        hold them. Every segment of an epoch holds the same number of frames,
        except the last, which holds the remainder. That number is chosen so
        that a segment is about ``SegmentBytes`` before compression (at least
        one frame) and is recorded in the header as ``frames_per_segment``.

        Args:
            epochfiles: Files of the epoch.
            epoch_id: The epoch's id.
            SegmentBytes: Target size of one segment in bytes, before
                compression. Default: the preference
                ``Ingestion.Image.Segment_Size`` (50e6). 0 writes no
                segments: all frames go in one flat file, ``frames.bin``,
                the format used before segments existed.
            Codec: ``'blosc-zstd'`` (lossless; Blosc with Zstd and byte
                shuffle) or ``'raw'``. Default: the preference
                ``Ingestion.Image.Segment_Codec``. If ``'blosc-zstd'`` cannot
                be used on this computer, a warning is given and the segments
                are stored ``'raw'``.

        MATLAB equivalent: ndi.daq.reader.image/ingest_epochfiles.
        """
        from .... import preferences
        from ....document import ndi_document

        if SegmentBytes is None:
            SegmentBytes = float(preferences.get("Ingestion.Image.Segment_Size"))  # noqa: N806
        if Codec is None:
            Codec = str(preferences.get("Ingestion.Image.Segment_Codec"))  # noqa: N806
        if SegmentBytes < 0:
            raise ValueError("SegmentBytes must not be negative.")
        if Codec not in ("raw", "blosc-zstd"):
            raise ValueError("Codec must be 'raw' or 'blosc-zstd'.")

        sz = [int(v) for v in self.framesize(epochfiles)]
        dorder = self.dimensionorder(epochfiles)
        dtype = self.datatype(epochfiles)
        n = int(self.numframes(epochfiles))
        all_frames = list(range(n))
        ft = self.frametimes(epochfiles, all_frames)

        # epoch clock and t0_t1, as the base daqreader_epochdata_ingested
        base = ndi_daq_reader.ingest_epochfiles(self, epochfiles, epoch_id)
        epochtable = base.document_properties["daqreader_epochdata_ingested"]["epochtable"]
        ec = epochtable["epochclock"]

        # always one time per frame (JSON null, MATLAB's NaN, for clockless epochs)
        ftrow = [] if ft is None else [float(v) for v in np.asarray(ft, dtype=float).reshape(-1)]
        if not ftrow:
            ftrow = [float("nan")] * max(n, 1)
        ftrow = [None if math.isnan(v) else v for v in ftrow]

        segmented = SegmentBytes > 0
        if segmented:
            fps = framesPerSegment(bytesPerFrame(sz, dtype), SegmentBytes)
            num_segments = math.ceil(n / fps)
            codec = usableCodec(Codec, dtype)
        else:
            fps, num_segments, codec = 0, 0, "raw"

        md = {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in dict(self.metadata(epochfiles)).items()
        }
        header = {
            "dimension_order": dorder,
            "dimension_size": sz,
            "data_type": dtype,
            "num_frames": n,
            "frametimes": ftrow,
            "clocktype": ec[0] if ec else "no_time",
            "metadata": md,
            "frames_per_segment": fps,
            "num_segments": num_segments,
            "segment_codec": codec,
        }

        d = ndi_document(
            "ingestion/daqreader_image_epochdata_ingested",
            daqreader_image_epochdata_ingested=header,
            daqreader_epochdata_ingested={"epochtable": epochtable},
            epochid={"epochid": epoch_id},
        )
        d.set_dependency_value("daqreader_id", self.id)

        if not segmented:
            frames = np.asarray(self.readframes(epochfiles, all_frames))
            d.add_file("frames.bin", writeSegment(frames, dtype, "raw"))
            return d

        # one file per segment; only one segment is in memory at a time
        for seg in range(1, num_segments + 1):
            f0, f1 = segmentFrames(seg, fps, n)
            frames = np.asarray(self.readframes(epochfiles, list(range(f0, f1 + 1))))
            d.add_file(segmentFileName(seg), writeSegment(frames, dtype, codec))
        return d

    # --- read-from-ingested-document API ----------------------------------

    def ingested_header(self, epochfiles: list[str], S: Any) -> dict[str, Any]:  # noqa: N803
        """The image header struct of an ingested epoch document."""
        d = self.getingesteddocument(epochfiles, S)
        return d.document_properties["daqreader_image_epochdata_ingested"]

    def numframes_ingested(self, epochfiles: list[str], S: Any) -> int:  # noqa: N803
        """Number of frames for an ingested image epoch."""
        return int(self.ingested_header(epochfiles, S)["num_frames"])

    def framesize_ingested(self, epochfiles: list[str], S: Any) -> list[int]:  # noqa: N803
        """``[Y X C Z T]`` extent for an ingested image epoch."""
        sz = self.ingested_header(epochfiles, S)["dimension_size"]
        return [int(v) for v in np.asarray(sz).reshape(-1)]

    def dimensionorder_ingested(self, epochfiles: list[str], S: Any) -> str:  # noqa: N803
        """Dimension order for an ingested image epoch."""
        return str(self.ingested_header(epochfiles, S)["dimension_order"])

    def datatype_ingested(self, epochfiles: list[str], S: Any) -> str:  # noqa: N803
        """Numeric class for an ingested image epoch."""
        return str(self.ingested_header(epochfiles, S)["data_type"])

    def frametimes_ingested(
        self,
        epochfiles: list[str],
        frameind: list[int] | None = None,
        S: Any = None,  # noqa: N803
    ) -> np.ndarray:
        """Per-frame times for an ingested image epoch.

        ``frameind`` is 0-based; ``None`` means every frame. A clockless
        epoch has NaN for each frame.
        """
        header = self.ingested_header(epochfiles, S)
        allt = _float_vector(header.get("frametimes"))
        if allt.size == 0:  # clockless epoch: reconstruct NaN per frame
            allt = np.full(int(header["num_frames"]), np.nan)
        if frameind is None:
            return allt
        return allt[np.asarray(frameind, dtype=int)]

    def readframes_ingested(
        self,
        epochfiles: list[str],
        frameind: list[int] | None = None,
        S: Any = None,  # noqa: N803
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> np.ndarray:
        """Read frames for an ingested image epoch.

        Reads the requested frames back from the binary files of the ingested
        document and returns them in ``YXCZT`` order with the timepoints as
        the trailing axis: ``(Y, X, C, Z, len(frameind))``. ``select_c`` /
        ``select_z`` subset the channel / plane axes (``None`` = all) by
        post-selection.

        If the document stores its frames in segments (see
        :meth:`ingest_epochfiles`), only the segments that hold a requested
        frame are opened. Documents made before segments existed hold all of
        their frames in one file, ``frames.bin``, and are read as before.

        Python-specific Notes:
            ``frameind``, ``select_c`` and ``select_z`` are 0-based.

        MATLAB equivalent: ndi.daq.reader.image/readframes_ingested.
        """
        d = self.getingesteddocument(epochfiles, S)
        header = d.document_properties["daqreader_image_epochdata_ingested"]
        sz = [int(v) for v in np.asarray(header["dimension_size"]).reshape(-1)]
        n = int(header["num_frames"])
        dtype = str(header["data_type"])

        if frameind is None:
            idx = np.arange(n)
        else:
            raw_idx = np.asarray(frameind).reshape(-1)
            idx = raw_idx.astype(int)
            if raw_idx.size and (np.any(idx != raw_idx) or np.any(idx < 0) or np.any(idx >= n)):
                raise IndexError(f"Frame indexes must be integers from 0 to {n - 1}.")

        if not isSegmented(header):
            # the format before segments: every frame in 'frames.bin'
            raw = readDocumentFile(S, d, "frames.bin", dtype, "raw")
            frames = shapeFrames(raw, sz, n)[:, :, :, :, idx]
        else:
            fps = int(header["frames_per_segment"])
            codec = str(header.get("segment_codec") or "raw")
            segment_of_frame = idx // fps + 1
            frames = None
            for seg in np.unique(segment_of_frame):
                f0, f1 = segmentFrames(int(seg), fps, n)
                raw = readDocumentFile(S, d, segmentFileName(int(seg)), dtype, codec)
                segframes = shapeFrames(raw, sz, f1 - f0 + 1)
                if frames is None:  # now the planes per frame are known
                    frames = np.zeros((*segframes.shape[:4], idx.size), dtype=segframes.dtype)
                here = np.flatnonzero(segment_of_frame == seg)
                frames[:, :, :, :, here] = segframes[:, :, :, :, idx[here] - f0]
            if frames is None:  # no frames were asked for
                frames = shapeFrames(np.zeros(0, dtype=_numpy_dtype(dtype)), sz, 0)

        if select_c is not None and len(select_c):
            frames = frames[:, :, list(select_c), :, :]
        if select_z is not None and len(select_z):
            frames = frames[:, :, :, list(select_z), :]
        return frames

    def getchannelsepoch_ingested(
        self, epochfiles: list[str], S: Any  # noqa: N803
    ) -> list[dict[str, Any]]:
        """Channels for an ingested image epoch."""
        return ndi_daq_reader_image.getchannelsepoch(self, epochfiles)

    def metadata_ingested(self, epochfiles: list[str], S: Any) -> dict[str, Any]:  # noqa: N803
        """Image-acquisition metadata for an ingested image epoch.

        Returns the standardized metadata recorded in the ingested epoch
        document header. Documents ingested before the metadata field existed
        do not carry it; then the default :func:`emptymetadata` is returned.
        A timing value the document stores as JSON null (MATLAB's NaN) comes
        back as NaN.
        """
        header = self.ingested_header(epochfiles, S)
        stored = header.get("metadata")
        if not isinstance(stored, dict):
            return emptymetadata()
        m = dict(stored)
        for key, default in emptymetadata().items():
            if key not in m:
                continue
            if isinstance(default, bool):
                if m[key] is not None:
                    m[key] = bool(m[key])
            elif m[key] is None:
                m[key] = float("nan")
        return m


def _float_vector(value: Any) -> np.ndarray:
    """A stored numeric vector as a 1-D float array, JSON null as NaN."""
    if value is None:
        return np.zeros(0)
    flat: list[float] = []

    def walk(v: Any) -> None:
        if isinstance(v, (list, tuple, np.ndarray)):
            for item in v:
                walk(item)
        else:
            flat.append(float("nan") if v is None else float(v))

    walk(value)
    return np.asarray(flat, dtype=float)
