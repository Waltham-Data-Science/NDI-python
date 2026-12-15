"""ndi.probe.image and ndi.element.image: frames read through a probe.

A TIFF movie epoch (the session of test_daq_reader_image_segments) is read
through its imaging probe, from the live files and after ingestion, the way
NDI-matlab's imageTiffstackTest and imageSegmentIngestTest read theirs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ndi.class_registry import get_class
from ndi.element.image import ndi_element_image
from ndi.gui.component.ProgressBarWindow import ndi_gui_component_ProgressBarWindow as PBW
from ndi.probe.image import ndi_probe_image
from ndi.time.clocktype import ndi_time_clocktype
from tests.test_daq_reader_image_segments import (
    TIMES,
    T,
    X,
    Y,
    _daq,
    _make_stack,
    _movie_session,
    _pin_image_prefs,
)

pytest.importorskip("tifffile")


@pytest.fixture(autouse=True)
def _silent():
    previous = PBW.silentModeDefault()
    PBW.silentModeDefault(True)
    yield
    PBW.silentModeDefault(previous)


@pytest.fixture(params=["live", "ingested"])
def movie(request, tmp_path, monkeypatch):
    """(session, probe, epoch id, truth) for a live and for an ingested epoch."""
    _pin_image_prefs(monkeypatch, "blosc-zstd", 4)
    truth = _make_stack()
    session = _movie_session(tmp_path / "exp", truth)
    if request.param == "ingested":
        ok, _ = _daq(session).ingest(ShowProgress=False)
        assert ok
        session.cache.clear()
    probes = session.getprobes(name="camera")
    assert len(probes) == 1
    probe = probes[0]
    et, _ = probe.epochtable()
    assert len(et) == 1
    return session, probe, et[0]["epoch_id"], truth


class TestRegistration:
    def test_the_registry_knows_both_classes(self):
        assert get_class("ndi.probe.image") is ndi_probe_image
        assert get_class("ndi.element.image") is ndi_element_image

    def test_class_names_are_matlabs(self):
        assert ndi_probe_image().ndi_element_class() == "ndi.probe.image"
        assert ndi_element_image().ndi_element_class() == "ndi.element.image"


class TestGetprobes:
    def test_an_imaging_type_gets_an_image_probe(self, movie):
        _, probe, _, _ = movie
        assert isinstance(probe, ndi_probe_image)
        assert probe.type == "wide-field-imaging"

    def test_it_is_rebuilt_as_an_image_probe_from_its_document(self, movie):
        session, probe, _, _ = movie
        again = session.getprobes(type="wide-field-imaging")
        assert len(again) == 1
        assert isinstance(again[0], ndi_probe_image)
        assert again[0].id == probe.id

    def test_other_types_are_unchanged(self):
        from ndi.probe import ndi_probe
        from ndi.session.session_base import ndi_session

        assert ndi_session._probe_class_for_type("n-trode") is ndi_probe
        assert ndi_session._probe_class_for_type("no-such-type") is ndi_probe
        assert ndi_session._probe_class_for_type("two-photon-imaging") is ndi_probe_image


class TestReadingFrames:
    def test_counts_and_sizes(self, movie):
        _, probe, epoch, _ = movie
        assert probe.numframes(epoch) == T
        assert probe.numframes(1) == T
        assert probe.framesize(epoch)[:2] == [Y, X]
        assert probe.samplerate(epoch) == -1

    def test_the_whole_epoch(self, movie):
        _, probe, epoch, truth = movie
        images, t, timeref = probe.readframes(epoch)
        np.testing.assert_array_equal(images, truth)
        np.testing.assert_allclose(t, TIMES)
        assert timeref.epoch == epoch
        assert timeref.clocktype == ndi_time_clocktype.DEV_LOCAL_TIME

    def test_a_time_window(self, movie):
        # MATLAB: p.readframes(epoch, times(4), times(7)) -> frames 4..7 (from 1)
        _, probe, epoch, truth = movie
        images, t, _ = probe.readframes(epoch, TIMES[3], TIMES[6])
        np.testing.assert_allclose(t, TIMES[3:7])
        np.testing.assert_array_equal(images, truth[:, :, :, :, 3:7])
        again, _, _ = probe.readimages(epoch, TIMES[3], TIMES[6])
        np.testing.assert_array_equal(again, images)
        series, _, _ = probe.readtimeseries(epoch, TIMES[3], TIMES[6])
        np.testing.assert_array_equal(series, images)

    def test_a_window_that_holds_no_frame_returns_no_frames(self, movie):
        _, probe, epoch, _ = movie
        images, t, _ = probe.readframes(epoch, TIMES[2] + 0.01, TIMES[2] + 0.02)
        assert images.shape == (Y, X, 1, 1, 0)
        assert t.size == 0

    def test_times_and_samples(self, movie):
        _, probe, epoch, _ = movie
        # 0-based: the first frame is sample 0
        np.testing.assert_allclose(probe.samples2times(epoch, [0, T - 1]), TIMES[[0, -1]])
        assert math.isnan(probe.samples2times(epoch, [T])[0])
        np.testing.assert_array_equal(
            probe.times2samples(epoch, [-math.inf, TIMES[4] + 0.01, math.inf]), [0, 4, T - 1]
        )

    def test_the_mean_image_recipe(self, movie):
        # what ndi.fun.data.meanImage does: the first frames, found by time
        _, probe, epoch, truth = movie
        n = min(5, probe.numframes(epoch))
        t = probe.samples2times(epoch, [0, n - 1])
        frames, _, _ = probe.readframes(epoch, t[0] - 1e-6, t[1] + 1e-6, select_c=[0])
        np.testing.assert_allclose(
            frames[:, :, 0, 0, :].astype(float).mean(axis=2),
            truth[:, :, 0, 0, :n].astype(float).mean(axis=2),
        )

    def test_no_line_timing_is_an_error_not_a_guess(self, movie):
        _, probe, epoch, _ = movie
        assert math.isnan(probe.imagemetadata(epoch)["line_period"])
        with pytest.raises(ValueError, match="line_period"):
            probe.linetimes(epoch)


class TestLineAndPixelTimes:
    def _with_metadata(self, monkeypatch, probe, **values):
        from ndi.daq.reader.image import emptymetadata

        m = {**emptymetadata(), **values}
        monkeypatch.setattr(type(probe), "imagemetadata", lambda self, epoch: m)

    def test_linetimes(self, movie, monkeypatch):
        _, probe, epoch, _ = movie
        self._with_metadata(monkeypatch, probe, israster=True, line_period=0.001)
        tl = probe.linetimes(epoch, TIMES[1], TIMES[2])
        assert tl.shape == (Y, 2)
        np.testing.assert_allclose(tl[:, 0], TIMES[1] + np.arange(Y) * 0.001)

    def test_pixeltimes_bidirectional(self, movie, monkeypatch):
        _, probe, epoch, _ = movie
        self._with_metadata(
            monkeypatch,
            probe,
            israster=True,
            line_period=0.001,
            dwell_time=1e-5,
            bidirectional=True,
        )
        tp = probe.pixeltimes(epoch, TIMES[0], TIMES[0])
        assert tp.shape == (Y, X, 1, 1, 1)
        first, second = tp[0, :, 0, 0, 0], tp[1, :, 0, 0, 0]
        np.testing.assert_allclose(first, TIMES[0] + np.arange(X) * 1e-5)
        # the second line is scanned in reverse
        np.testing.assert_allclose(second, TIMES[0] + 0.001 + np.arange(X - 1, -1, -1) * 1e-5)


class TestElementImage:
    def test_a_direct_element_reads_through_its_probe(self, movie):
        session, probe, epoch, truth = movie
        element = ndi_element_image(
            session=session,
            name="camera_copy",
            reference=1,
            type="image",
            underlying_element=probe,
            direct=True,
            subject_id=probe.subject_id,
        )
        images, t, _ = element.readframes(epoch, TIMES[3], TIMES[6])
        np.testing.assert_array_equal(images, truth[:, :, :, :, 3:7])
        np.testing.assert_allclose(t, TIMES[3:7])
        assert element.samplerate(epoch) == -1
        np.testing.assert_allclose(element.samples2times(epoch, [0]), TIMES[[0]])

    def test_a_non_direct_element_is_refused(self):
        element = ndi_element_image(name="x", reference=1, type="image", direct=False)
        with pytest.raises(NotImplementedError, match="non-direct"):
            element.readframes(1)
