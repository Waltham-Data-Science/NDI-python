"""Ingested image epochs: frames stored in segments, and read back.

Mirrors NDI-matlab's ``ndi.unittest.daq.imageSegmentTest`` (the arithmetic and
the codecs) and ``ndi.unittest.daq.imageSegmentIngestTest`` (a movie epoch
ingested with each layout and read back through the DAQ system).

What these cannot show is that Python reads a document MATLAB wrote. The
closest thing here is ``TestTheBytesMatlabWrites``, which builds segment files
by hand, byte for byte as ``ndi.daq.reader.image.encodeSegment`` defines them
(column-major, little-endian; one Blosc v1 container, Zstd with byte shuffle),
and reads those.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ndi
import ndi.preferences
from ndi.daq.reader import image as image_reader
from ndi.daq.reader.image import ndi_daq_reader_image
from ndi.daq.reader.image.ndr import ndi_daq_reader_image_ndr
from ndi.daq.system_image import ndi_daq_system_image
from ndi.file.navigator import ndi_file_navigator
from ndi.gui.component.ProgressBarWindow import ndi_gui_component_ProgressBarWindow as PBW
from ndi.query import ndi_query
from ndi.session.dir import ndi_session_dir
from ndi.subject import ndi_subject

tifffile = pytest.importorskip("tifffile")
numcodecs = pytest.importorskip("numcodecs")


@pytest.fixture(autouse=True)
def _silent():
    previous = PBW.silentModeDefault()
    PBW.silentModeDefault(True)
    yield
    PBW.silentModeDefault(previous)


# ---------------------------------------------------------------------------
# The arithmetic (imageSegmentTest)
# ---------------------------------------------------------------------------


class TestSegmentArithmetic:
    def test_bytes_per_frame(self):
        assert image_reader.bytesPerFrame([512, 512, 1, 1, 100], "uint16") == 512 * 512 * 2
        assert image_reader.bytesPerFrame([10, 8, 3, 2, 5], "uint8") == 10 * 8 * 3 * 2
        # extents that are missing or 0 count as 1
        assert image_reader.bytesPerFrame([10, 8], "double") == 10 * 8 * 8
        assert image_reader.bytesPerFrame([10, 8, 0, 0, 4], "single") == 10 * 8 * 4

    def test_bytes_per_element(self):
        for name, size in (("uint8", 1), ("int16", 2), ("single", 4), ("double", 8), ("UINT32", 4)):
            assert image_reader.bytesPerElement(name) == size
        with pytest.raises(ValueError, match="Unknown image data type"):
            image_reader.bytesPerElement("cell")

    def test_frames_per_segment(self):
        assert image_reader.framesPerSegment(512 * 512 * 2, 50e6) == 95
        assert image_reader.framesPerSegment(100, 1000) == 10
        assert image_reader.framesPerSegment(100, 1099) == 10
        # a frame bigger than the segment gets a segment to itself
        assert image_reader.framesPerSegment(100, 1) == 1

    def test_segment_frames_are_zero_based_and_inclusive(self):
        # MATLAB: segmentFrames(1,4,10) is [1 4]; the same frames from 0 here
        assert image_reader.segmentFrames(1, 4, 10) == (0, 3)
        assert image_reader.segmentFrames(2, 4, 10) == (4, 7)
        assert image_reader.segmentFrames(3, 4, 10) == (8, 9)  # the remainder
        with pytest.raises(ValueError, match="There is no segment 4"):
            image_reader.segmentFrames(4, 4, 10)

    @pytest.mark.parametrize("num_frames", [1, 7, 10, 95, 96, 191])
    @pytest.mark.parametrize("fps", [1, 3, 4, 95, 1000])
    def test_every_segment_covers_every_frame_once(self, num_frames, fps):
        seen = []
        for seg in range(1, math.ceil(num_frames / fps) + 1):
            f0, f1 = image_reader.segmentFrames(seg, fps, num_frames)
            seen.extend(range(f0, f1 + 1))
        assert seen == list(range(num_frames))

    def test_segment_file_name_counts_from_one(self):
        assert image_reader.segmentFileName(1) == "frames_seg.bin_1"
        assert image_reader.segmentFileName(12) == "frames_seg.bin_12"
        with pytest.raises(ValueError):
            image_reader.segmentFileName(0)

    def test_is_segmented(self):
        assert image_reader.isSegmented({"frames_per_segment": 4})
        assert not image_reader.isSegmented({"frames_per_segment": 0})
        # documents made before segments existed have no such field
        assert not image_reader.isSegmented({"num_frames": 10})
        # ... and MATLAB writes an empty value as []
        assert not image_reader.isSegmented({"frames_per_segment": []})

    def test_shape_frames_is_column_major(self):
        # the first element varies along Y, as MATLAB's reshape fills it
        data = np.arange(2 * 3 * 4, dtype="<u2")
        frames = image_reader.shapeFrames(data, [2, 3, 1, 1, 4], 4)
        assert frames.shape == (2, 3, 1, 1, 4)
        assert frames[1, 0, 0, 0, 0] == 1
        assert frames[0, 1, 0, 0, 0] == 2
        assert frames[0, 0, 0, 0, 1] == 6
        # planes are worked out from the amount of data
        assert image_reader.shapeFrames(data, [2, 3, 1], 2).shape == (2, 3, 1, 2, 2)
        assert image_reader.shapeFrames(data[:0], [2, 3, 1], 0).shape == (2, 3, 1, 1, 0)
        with pytest.raises(ValueError, match="do not hold"):
            image_reader.shapeFrames(data[:-1], [2, 3, 1], 4)

    def test_static_methods_are_on_the_class_as_in_matlab(self):
        assert ndi_daq_reader_image.framesPerSegment(100, 1000) == 10
        assert ndi_daq_reader_image.segmentFileName(2) == "frames_seg.bin_2"

    def test_emptymetadata_has_matlabs_fields(self):
        m = image_reader.emptymetadata()
        assert list(m) == [
            "israster",
            "frame_period",
            "line_period",
            "dwell_time",
            "lines_per_frame",
            "pixels_per_line",
            "bidirectional",
        ]
        assert m["israster"] is False and m["bidirectional"] is False
        assert math.isnan(m["line_period"])


class TestCodecs:
    @pytest.mark.parametrize("codec", ["raw", "blosc-zstd"])
    @pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "single", "double"])
    def test_round_trip(self, codec, dtype):
        rng = np.random.default_rng(0)
        frames = (rng.random((6, 5, 2, 1, 3)) * 100).astype(image_reader._numpy_dtype(dtype))
        data = image_reader.decodeSegment(image_reader.encodeSegment(frames, codec), dtype, codec)
        np.testing.assert_array_equal(image_reader.shapeFrames(data, [6, 5, 2, 1, 3], 3), frames)

    def test_file_round_trip(self, tmp_path):
        frames = np.arange(4 * 3 * 2, dtype="<u2").reshape((4, 3, 1, 1, 2), order="F")
        for codec in ("raw", "blosc-zstd"):
            name = image_reader.writeSegment(frames, "uint16", codec)
            with open(name, "rb") as f:
                data = image_reader.decodeSegment(f.read(), "uint16", codec)
            np.testing.assert_array_equal(image_reader.shapeFrames(data, [4, 3, 1], 2), frames)

    def test_usable_codec(self):
        assert image_reader.usableCodec("raw", "uint16") == "raw"
        assert image_reader.usableCodec("blosc-zstd", "uint16") == "blosc-zstd"

    def test_a_codec_that_cannot_be_used_falls_back_to_raw(self, monkeypatch):
        def broken():
            raise ImportError("no numcodecs here")

        monkeypatch.setattr(image_reader, "_blosc", broken)
        with pytest.warns(UserWarning, match="stored without compression"):
            assert image_reader.usableCodec("blosc-zstd", "uint16") == "raw"


class TestTheBytesMatlabWrites:
    """Segment files made by hand, as NDI-matlab's encodeSegment defines them."""

    def test_raw_is_column_major_little_endian(self):
        # two 2x3 uint16 frames; MATLAB's frames(:) runs down the columns
        frames = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint16)
        frames = np.moveaxis(frames, 0, -1).reshape(2, 3, 1, 1, 2)  # (Y, X, C, Z, T)
        column_major = [1, 4, 2, 5, 3, 6, 7, 10, 8, 11, 9, 12]
        by_hand = b"".join(int(v).to_bytes(2, "little") for v in column_major)
        assert image_reader.encodeSegment(frames, "raw") == by_hand
        data = image_reader.decodeSegment(by_hand, "uint16", "raw")
        np.testing.assert_array_equal(image_reader.shapeFrames(data, [2, 3, 1], 2), frames)

    def test_blosc_container_is_what_blosc_matlab_and_zarr_write(self):
        # ndr.format.blosc.encode(frames,'cname','zstd','shuffle',1) makes one
        # Blosc v1 container of typecast(frames(:),'uint8') with typesize =
        # the element size. Build that container independently of encodeSegment.
        frames = (
            (np.arange(8 * 6 * 5) * 37 % 4096).astype("<u2").reshape((8, 6, 1, 1, 5), order="F")
        )
        raw = frames.tobytes(order="F")
        container = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE).encode(
            np.frombuffer(raw, dtype="<u2")
        )
        # byte 3 of a Blosc v1 header is the typesize; bytes 4..7 the raw size
        assert container[3] == 2
        assert int.from_bytes(container[4:8], "little") == len(raw)
        data = image_reader.decodeSegment(bytes(container), "uint16", "blosc-zstd")
        np.testing.assert_array_equal(image_reader.shapeFrames(data, [8, 6, 1], 5), frames)


# ---------------------------------------------------------------------------
# A movie epoch, ingested and read back (imageSegmentIngestTest)
# ---------------------------------------------------------------------------

Y, X, T = 10, 8, 10
BYTES_PER_FRAME = Y * X * 2  # uint16
TIMES = np.arange(T) * 0.05 + 100

# frames_per_segment 0 means "not segmented"
LAYOUTS = {
    "rawSegments": ("raw", 4),
    "bloscSegments": ("blosc-zstd", 4),
    "oneFramePerFile": ("raw", 1),
    "oneBigSegment": ("raw", 1000),
    "notSegmented": ("raw", 0),
}


def _make_stack() -> np.ndarray:
    """(Y, X, 1, 1, T) uint16, every pixel of every frame different."""
    t, y, x = np.meshgrid(np.arange(T), np.arange(Y), np.arange(X), indexing="ij")
    stack = (500 + 1000 * t + 10 * y + x).astype(np.uint16)  # (T, Y, X)
    return np.moveaxis(stack, 0, -1).reshape(Y, X, 1, 1, T)


def _movie_session(session_dir, truth):
    """A session with one image DAQ system and one movie epoch."""
    session_dir.mkdir()
    tifffile.imwrite(session_dir / "movieB.tif", np.moveaxis(truth[:, :, 0, 0, :], -1, 0))
    np.savetxt(session_dir / "movieB_frametimes.txt", TIMES, fmt="%.10f")
    (session_dir / "movieB.epochprobemap.ndi").write_text(
        "name\treference\ttype\tdevicestring\tsubjectstring\n"
        "camera\t1\twide-field-imaging\timage1:image1\tmouse1@nosuchlab.org\n"
    )
    session = ndi_session_dir("imgseg", session_dir)
    session.database_add(ndi_subject("mouse1@nosuchlab.org", "").newdocument())
    nav = ndi_file_navigator(
        session=session,
        fileparameters=["#.tif", "#.epochprobemap.ndi"],
        epochprobemap_class="ndi.epoch.epochprobemap_daqsystem",
        epochprobemap_fileparameters=[r"(.*)\.epochprobemap.ndi"],
    )
    dev = ndi_daq_system_image("image1", nav, ndi_daq_reader_image_ndr("tiffstack"))
    session.daqsystem_add(dev)
    session.cache.clear()
    return session


def _daq(session):
    d = session.daqsystem_load(name="image1")
    return d[0] if isinstance(d, list) else d


def _pin_image_prefs(monkeypatch, codec, frames_per_segment):
    real_get = ndi.preferences.get

    def fake_get(path):
        if path == "Ingestion.Image.Segment_Size":
            return frames_per_segment * BYTES_PER_FRAME
        if path == "Ingestion.Image.Segment_Codec":
            return codec
        return real_get(path)

    monkeypatch.setattr(ndi.preferences, "get", fake_get)


class TestPreferences:
    def test_defaults_match_matlab(self):
        items = {}
        for i in ndi.preferences.list_items():
            items[(i["category"], i["subcategory"], i["name"])] = i
        assert items[("Ingestion", "Image", "Segment_Size")]["default_value"] == 50e6
        assert items[("Ingestion", "Image", "Segment_Codec")]["default_value"] == "blosc-zstd"


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_ingest_and_read(tmp_path, monkeypatch, layout):
    codec, frames_per_segment = LAYOUTS[layout]
    _pin_image_prefs(monkeypatch, codec, frames_per_segment)
    truth = _make_stack()
    session = _movie_session(tmp_path / "exp", truth)
    dev = _daq(session)

    et = dev.epochtable()
    assert len(et) == 1
    epoch = et[0]["epoch_id"]

    # the live files, before ingestion
    np.testing.assert_array_equal(dev.readframes(epoch), truth)
    assert dev.numframes(1) == T

    ok, _ = dev.ingest(ShowProgress=False)
    assert ok
    session.cache.clear()
    dev = _daq(session)
    files = dev.epochtable()[0]["underlying_epochs"]["underlying"]
    assert files[0].startswith("epochid://"), "the epoch should now be an ingested one"

    # ---- the ingested document ----
    docs = session.database_search(ndi_query("").isa("daqreader_image_epochdata_ingested"))
    assert len(docs) == 1
    header = docs[0].document_properties["daqreader_image_epochdata_ingested"]
    names = sorted(fi["name"] for fi in docs[0].document_properties["files"]["file_info"])
    assert header["num_frames"] == T
    if frames_per_segment == 0:
        assert not image_reader.isSegmented(header)
        assert header["num_segments"] == 0
        assert names == ["frames.bin"]
    else:
        expected = math.ceil(T / frames_per_segment)
        assert image_reader.isSegmented(header)
        assert header["frames_per_segment"] == frames_per_segment
        assert header["num_segments"] == expected
        assert header["segment_codec"] == codec
        assert names == sorted(image_reader.segmentFileName(s) for s in range(1, expected + 1))

    # ---- read back: everything, single frames, across segments ----
    assert dev.numframes(epoch) == T
    assert dev.framesize(epoch)[:2] == [Y, X]
    assert dev.datatype(epoch) == "uint16"
    assert dev.dimensionorder(epoch) == "YXCZT"
    np.testing.assert_array_equal(dev.readframes(epoch), truth)
    for f in range(T):
        np.testing.assert_array_equal(dev.readframes(epoch, [f]), truth[:, :, :, :, [f]])
    pick = [8, 1, 4, 3, 9, 1]  # out of order, repeated, spanning segments
    np.testing.assert_array_equal(dev.readframes(epoch, pick), truth[:, :, :, :, pick])
    run = list(range(2, 8))  # across segment edges
    np.testing.assert_array_equal(dev.readframes(epoch, run), truth[:, :, :, :, run])
    assert dev.readframes(epoch, []).shape == (Y, X, 1, 1, 0)
    np.testing.assert_allclose(dev.frametimes(epoch), TIMES)
    np.testing.assert_allclose(dev.frametimes(epoch, [3, 6]), TIMES[[3, 6]])
    with pytest.raises(IndexError, match="from 0 to 9"):
        dev.readframes(epoch, [T])

    m = dev.metadata(epoch)
    assert m["israster"] is False and math.isnan(m["line_period"])
    assert [c["name"] for c in dev.getchannelsepoch(epoch)] == ["image1"]
    assert dev.epochclock(epoch)[0].value == "dev_local_time"


def test_a_single_frame_opens_only_its_segment(tmp_path, monkeypatch):
    """The point of segments: one frame costs one segment, not the epoch."""
    _pin_image_prefs(monkeypatch, "blosc-zstd", 4)
    truth = _make_stack()
    session = _movie_session(tmp_path / "exp", truth)
    ok, _ = _daq(session).ingest(ShowProgress=False)
    assert ok
    session.cache.clear()
    dev = _daq(session)
    epoch = dev.epochtable()[0]["epoch_id"]

    opened = []
    real_open = type(session).database_openbinarydoc

    def spying_open(self, doc_or_id, filename):
        opened.append(filename)
        return real_open(self, doc_or_id, filename)

    monkeypatch.setattr(type(session), "database_openbinarydoc", spying_open)
    np.testing.assert_array_equal(dev.readframes(epoch, [5]), truth[:, :, :, :, [5]])
    assert opened == ["frames_seg.bin_2"]  # frames 4..7
    opened.clear()
    dev.readframes(epoch, [9, 0])
    assert sorted(opened) == ["frames_seg.bin_1", "frames_seg.bin_3"]


def test_a_document_without_the_segment_fields_reads_as_flat(tmp_path, monkeypatch):
    """Documents made before segments existed carry no segment fields at all."""
    _pin_image_prefs(monkeypatch, "raw", 0)
    truth = _make_stack()
    session = _movie_session(tmp_path / "exp", truth)
    dev = _daq(session)
    files = dev.epochtable()[0]["underlying_epochs"]["underlying"]
    d = dev.daqreader.ingest_epochfiles(files, "epoch_old")
    session.database_add(d)
    stored = session.database_search(ndi_query("epochid.epochid") == "epoch_old")[0]
    # the database validates new documents against today's schema, so the old
    # shape is made after the fact: drop the fields from what the reader sees
    for key in ("frames_per_segment", "num_segments", "segment_codec"):
        del stored.document_properties["daqreader_image_epochdata_ingested"][key]
    monkeypatch.setattr(dev.daqreader, "getingesteddocument", lambda epochfiles, S: stored)
    frames = dev.daqreader.readframes_ingested(["epochid://epoch_old"], [7, 2], session)
    np.testing.assert_array_equal(frames, truth[:, :, :, :, [7, 2]])
