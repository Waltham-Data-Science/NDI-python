"""What Python needs to read a Fitzpatrick-lab-era two-photon dataset.

NDI-matlab's importer for the dataset of Li, Van Hooser, Mazurek, White and
Fitzpatrick 2008 (VH-Lab/NDI-matlab#1370, #1401) writes sessions that use two
new document types ('imageROI', 'imageFieldRegistration'), a DAQ reader class
that Python did not have (vhlabvisspike2nosmr), and a handful of ndi.fun
helpers that the MATLAB tutorial and viewers call. These tests build a small
session of the same shape in Python and read it back with the ported helpers.

They do not read the published dataset: nothing here reaches NDI Cloud.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("tifffile")

import ndi.fun.data as fun_data  # noqa: E402
import ndi.fun.dataset as fun_dataset  # noqa: E402
import ndi.fun.doc as fun_doc  # noqa: E402
import ndi.fun.doc_table as fun_doc_table  # noqa: E402
import ndi.fun.plot as fun_plot  # noqa: E402
import ndi.fun.session as fun_session  # noqa: E402
import ndi.fun.table as fun_table  # noqa: E402
from ndi.class_registry import get_class  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.gui.component.ProgressBarWindow import (  # noqa: E402
    ndi_gui_component_ProgressBarWindow as PBW,
)
from ndi.query import ndi_query  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.time.syncrule import ndi_time_syncrule_filematch  # noqa: E402
from ndi.time.syncrule.filefind import ndi_time_syncrule_filefind  # noqa: E402
from tests.test_daq_reader_image_segments import (  # noqa: E402
    X,
    Y,
    _daq,
    _make_stack,
    _pin_image_prefs,
)
from tests.test_daq_reader_image_segments import _movie_session as _base_movie_session  # noqa: E402


@pytest.fixture(autouse=True)
def _silent():
    previous = PBW.silentModeDefault()
    PBW.silentModeDefault(True)
    yield
    PBW.silentModeDefault(previous)


# ---------------------------------------------------------------------------
# A small session shaped like one the Li 2008 importer writes
# ---------------------------------------------------------------------------

EPOCH_PROBEMAP = (
    "name\treference\ttype\tdevicestring\tsubjectstring\n"
    "tp\t1\ttwo-photon-imaging\timage1:image1\tmouse1@nosuchlab.org\n"
)


@pytest.fixture
def imaging_session(tmp_path, monkeypatch):
    """(session, probe, epoch id, truth): an ingested two-photon movie with cells."""
    _pin_image_prefs(monkeypatch, "blosc-zstd", 4)
    truth = _make_stack()
    session = _base_movie_session(tmp_path / "exp", truth)
    # the same movie, but as a two-photon probe named 'tp'
    (tmp_path / "exp" / "movieB.epochprobemap.ndi").write_text(EPOCH_PROBEMAP)
    session.cache.clear()
    ok, _ = _daq(session).ingest(ShowProgress=False)
    assert ok
    session.cache.clear()

    probes = session.getprobes(type="two-photon-imaging")
    assert len(probes) == 1
    probe = probes[0]
    epoch = probe.epochtable()[0][0]["epoch_id"]
    subject_id = probe.subject_id

    # the subject: date of birth, experiment day, eye opening, training
    def about_subject(kind, name, value):
        d = session.newdocument(kind, **{f"{kind}.name": name, f"{kind}.string_value": value})
        d.set_dependency_value("subject_id", subject_id)
        session.database_add(d)

    about_subject("measurement", "Date of birth", "2007-05-01")
    about_subject("treatment", "Non-survival experiment time", "2007-06-02")
    about_subject("treatment", "Premature eye opening", "2007-05-31")
    about_subject("treatment", "grating direction-of-motion visual stimulation", "3 hours")

    # three cells on the probe, as ndi.element.timeseries of type 'roi'
    cells = []
    for i in range(3):
        cell = ndi_element_timeseries(
            session=session,
            name=f"cell_{i + 1}_ref_t00001",
            reference=1,
            type="roi",
            underlying_element=probe,
            direct=False,
            subject_id=subject_id,
        )
        session.database_add(cell.newdocument())
        cells.append(cell)

    def roi_doc(cell, epochid, cx, cy, present=1):
        d = session.newdocument(
            "data/imageROI",
            **{
                "epochid.epochid": epochid,
                "imageROI.centroid_x": cx,
                "imageROI.centroid_y": cy,
                "imageROI.n_vertices": 4,
                "imageROI.vertices_x": [cx - 1, cx + 1, cx + 1, cx - 1],
                "imageROI.vertices_y": [cy - 1, cy - 1, cy + 1, cy + 1],
                "imageROI.present": present,
                "imageROI.image_size": [Y, X],
            },
        )
        d.set_dependency_value("element_id", cell.id)
        d.set_dependency_value("image_element_id", probe.id)
        session.database_add(d)

    roi_doc(cells[0], epoch, 3.0, 4.0)
    roi_doc(cells[0], "another_epoch", 30.0, 40.0)  # the same cell elsewhere
    roi_doc(cells[1], "another_epoch", 5.0, 6.0)  # only drawn in another recording
    roi_doc(cells[2], epoch, 7.0, 2.0, present=0)

    reg = session.newdocument(
        "data/imageFieldRegistration",
        **{
            "epochid.epochid": epoch,
            "imageFieldRegistration.group_name": "stack1",
            "imageFieldRegistration.reference_epochid": epoch,
            "imageFieldRegistration.depth": 150,
            "imageFieldRegistration.offset_x": 2,
            "imageFieldRegistration.offset_y": -1,
            "imageFieldRegistration.initial_drift_x": 0.5,
            "imageFieldRegistration.initial_drift_y": 0.25,
            "imageFieldRegistration.has_drift_correction": 1,
        },
    )
    reg.set_dependency_value("image_element_id", probe.id)
    session.database_add(reg)
    return session, probe, epoch, truth, cells


# ---------------------------------------------------------------------------
# document types
# ---------------------------------------------------------------------------


class TestDocumentTypes:
    def test_the_new_types_are_installed_and_stored(self, imaging_session):
        session = imaging_session[0]
        assert len(session.database_search(ndi_query("").isa("imageROI"))) == 4
        assert len(session.database_search(ndi_query("").isa("imageFieldRegistration"))) == 1

    def test_an_image_roi_is_an_epochid_document(self, imaging_session):
        session, _, epoch, _, _ = imaging_session
        docs = session.database_search(
            ndi_query("").isa("imageROI") & (ndi_query("epochid.epochid") == epoch)
        )
        assert len(docs) == 2


# ---------------------------------------------------------------------------
# ndi.fun helpers
# ---------------------------------------------------------------------------


class TestDependencyValue:
    def test_present_absent_and_single_struct(self, imaging_session):
        session, probe, _, _, cells = imaging_session
        doc = session.database_search(ndi_query("base.id") == cells[0].id)[0]
        assert fun_doc.dependencyValue(doc, "underlying_element_id") == probe.id
        assert fun_doc.dependencyValue(doc, "no_such_dependency") == ""
        # MATLAB writes a single dependency as a struct, not a list
        assert fun_doc.dependencyValue({"depends_on": {"name": "a", "value": "1"}}, "a") == "1"
        assert fun_doc.dependencyValue({"base": {}}, "a") == ""


class TestSessionAndDataset:
    def test_name_is_the_reference(self, imaging_session):
        assert fun_session.name(imaging_session[0]) == "imgseg"

    def test_name_falls_back_to_the_folder(self, tmp_path):
        class NoReference:
            reference = ""

            def getpath(self):
                return tmp_path / "f576"

        assert fun_session.name(NoReference()) == "f576"

    def test_sessions_passes_a_list_through(self, imaging_session):
        session = imaging_session[0]
        assert fun_dataset.sessions([session]) == [session]
        with pytest.raises(TypeError, match="ndi.dataset"):
            fun_dataset.sessions("not a dataset")

    def test_sessions_opens_every_session_of_a_dataset(self, imaging_session, tmp_path):
        from ndi.dataset import ndi_dataset_dir

        session = imaging_session[0]
        dataset = ndi_dataset_dir("ds", tmp_path / "dataset")
        dataset.add_linked_session(session)
        opened = fun_dataset.sessions(dataset)
        assert [s.id() for s in opened] == [session.id()]


class TestSubjectAge:
    def test_ages_in_days(self, imaging_session):
        t = fun_doc_table.subjectAge(imaging_session[0])
        assert len(t) == 1
        row = t.iloc[0]
        assert row.subjectName == "mouse1@nosuchlab.org"
        assert row.dateOfBirth == "2007-05-01"
        assert row.experimentDate == "2007-06-02"
        assert row.ageDays == 32
        assert row.eyeOpeningDate == "2007-05-31"
        assert row.daysEyesOpen == 2

    def test_a_missing_or_malformed_date_is_nan(self):
        assert math.isnan(fun_doc_table._days_between("", "2007-06-02"))
        assert math.isnan(fun_doc_table._days_between("June 2 2007", "2007-06-02"))
        assert fun_doc_table._days_between("2007-06-02", "2007-06-02") == 0

    def test_across_sessions(self, imaging_session):
        session = imaging_session[0]
        t = fun_doc_table.subjectAgeAcrossSessions([session, session])
        assert list(t.sessionIndex) == [0, 1]  # 0-based: an index into the list
        assert list(t.sessionName) == ["imgseg", "imgseg"]
        assert list(t.sessionId) == [session.id()] * 2
        assert list(t[["subjectName", "ageDays", "daysEyesOpen"]].iloc[1]) == [
            "mouse1@nosuchlab.org",
            32,
            2,
        ]

    def test_the_tutorials_treatment_query(self, imaging_session):
        q = ndi_query("").isa("treatment") & ndi_query("treatment.name").contains(
            "direction-of-motion visual stimulation"
        )
        assert len(imaging_session[0].database_search(q)) == 1


class TestRoiTables:
    def test_roi_element(self, imaging_session):
        session, probe, _, _, cells = imaging_session
        t, probes = fun_doc_table.roiElement(session)
        assert [p.id for p in probes] == [probe.id]
        assert sorted(t.elementId) == sorted(c.id for c in cells)
        assert set(t.probeIndex) == {0}
        assert set(t.subjectId) == {probe.subject_id}
        assert sorted(t.elementName) == [f"cell_{i}_ref_t00001" for i in (1, 2, 3)]

    def test_image_roi_prefers_the_asked_epoch(self, imaging_session):
        session, probe, epoch, _, cells = imaging_session
        t = fun_doc_table.imageROI(session, probe, epoch).set_index("elementId")
        assert len(t) == 3
        # cell 1 has a document for this recording and for another: this one wins
        assert (t.loc[cells[0].id, "x"], t.loc[cells[0].id, "y"]) == (3.0, 4.0)
        assert t.loc[cells[0].id, "fromEpoch"] == epoch
        # cell 2 was only drawn in another recording
        assert t.loc[cells[1].id, "fromEpoch"] == "another_epoch"
        assert t.loc[cells[2].id, "present"] == 0
        np.testing.assert_array_equal(t.loc[cells[0].id, "verticesX"], [2, 4, 4, 2])

    def test_image_field_registration(self, imaging_session):
        session, probe, epoch, _, _ = imaging_session
        t = fun_doc_table.imageFieldRegistration(session)
        assert len(t) == 1
        row = t.iloc[0]
        assert (row.probeId, row.epochid, row.groupName) == (probe.id, epoch, "stack1")
        assert (row.depth, row.offsetX, row.offsetY) == (150, 2, -1)
        assert (row.driftX, row.driftY) == (0.5, 0.25)
        assert row.hasDriftCorrection is True or row.hasDriftCorrection == True  # noqa: E712

    def test_shift_positions(self, imaging_session):
        session, probe, epoch, _, cells = imaging_session
        t = fun_doc_table.imageROI(session, probe, epoch)
        shifted = fun_table.shiftPositions(t, 0.5, float("nan"))  # NaN counts as 0
        np.testing.assert_allclose(shifted.x, t.x - 0.5)
        np.testing.assert_allclose(shifted.y, t.y)
        np.testing.assert_allclose(shifted.verticesX.iloc[0], t.verticesX.iloc[0] - 0.5)
        per_row = fun_table.shiftPositions(t, [1, 2, 3], [0, 0, 0])
        np.testing.assert_allclose(per_row.x, t.x - np.array([1, 2, 3]))
        assert t.x.iloc[0] != shifted.x.iloc[0], "the input table is not changed"
        with pytest.raises(ValueError, match="one value per row"):
            fun_table.shiftPositions(t, [1, 2], 0)


class TestMeanImage:
    def test_mean_of_the_first_frames(self, imaging_session):
        _, probe, epoch, truth, _ = imaging_session
        im = fun_data.meanImage(probe, epoch, NumFrames=5)
        assert im.shape == (Y, X)
        np.testing.assert_allclose(im, truth[:, :, 0, 0, :5].astype(float).mean(axis=2))

    def test_more_frames_than_there_are(self, imaging_session):
        _, probe, epoch, truth, _ = imaging_session
        im = fun_data.meanImage(probe, epoch)  # default 50; the epoch has 10
        np.testing.assert_allclose(im, truth[:, :, 0, 0, :].astype(float).mean(axis=2))


class TestPlots:
    @pytest.fixture
    def ax(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        yield ax
        plt.close(fig)

    def test_field_image_uses_matlabs_pixel_coordinates(self, ax):
        im = np.arange(20, dtype=float).reshape(4, 5)
        h = fun_plot.fieldImage(ax, im)
        # the centre of the first pixel is (1, 1); y increases downward
        assert tuple(h.get_extent()) == (0.5, 5.5, 4.5, 0.5)
        rgb = h.get_array()
        assert rgb.shape == (4, 5, 3)
        assert rgb.min() == 0 and rgb.max() == 1
        np.testing.assert_array_equal(rgb[:, :, 0], rgb[:, :, 2])  # gray
        shifted = fun_plot.fieldImage(ax, im, Offset=(2, 1))
        assert tuple(shifted.get_extent()) == (-1.5, 3.5, 3.5, -0.5)

    def test_field_image_of_a_flat_image_does_not_divide_by_zero(self, ax):
        h = fun_plot.fieldImage(ax, np.full((3, 3), 7.0))
        assert np.isfinite(h.get_array()).all()

    def test_roi_outlines_are_closed_and_skip_empty(self, ax):
        lines = fun_plot.roiOutlines(ax, [[1, 2, 2], [], [5, 6, 6]], [[1, 1, 2], [], [5, 5, 6]])
        assert len(lines) == 2
        x, y = lines[0].get_data()
        assert (x[0], y[0]) == (x[-1], y[-1]) and len(x) == 4


# ---------------------------------------------------------------------------
# setup: the DAQ systems of that era
# ---------------------------------------------------------------------------


class TestFitzpatricklab:
    def test_the_reader_class_is_registered(self):
        from ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr import (
            ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr as nosmr,
        )

        name = "ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr"
        assert get_class(name) is nosmr
        assert nosmr().newdocument().document_properties["daqreader"]["ndi_daqreader_class"] == name

    def test_setup_makes_the_two_daq_systems_and_the_sync_rule(self, tmp_path):
        import ndi.setup

        assert "fitzpatricklab" in ndi.setup.LAB_WRAPPERS
        assert "fitzpatricklab" in ndi.setup.labNames()
        session = ndi_session_dir("f576", tmp_path)
        ndi.setup.fitzpatricklab(session)
        daqs = session.daqsystem_load(name="(.*)")
        by_name = {d.name: d for d in daqs}
        assert sorted(by_name) == ["vhprairieview", "vhvis_spike2"]
        assert type(by_name["vhvis_spike2"].daqreader).__name__.endswith("vhlabvisspike2nosmr")
        assert by_name["vhprairieview"].daqreader.ndr_reader_string == "prairieview"
        rules = session.syncgraph.rules
        filefinds = [r for r in rules if isinstance(r, ndi_time_syncrule_filefind)]
        assert len(filefinds) == 1
        assert filefinds[0].parameters["syncfilename"] == "vhprairieview2vhvis_spike2time.txt"

    def test_a_session_with_these_systems_reopens(self, tmp_path):
        """The published dataset names these classes; reopening must rebuild them."""
        import ndi.setup

        ndi.setup.fitzpatricklab(ndi_session_dir("f576", tmp_path))
        again = ndi_session_dir("f576", tmp_path)
        names = sorted(d.name for d in again.daqsystem_load(name="(.*)"))
        assert names == ["vhprairieview", "vhvis_spike2"]


class TestStimulusReaderWithoutSpike2File:
    scipy_io = pytest.importorskip("scipy.io")
    pytest.importorskip("vhlib.StimDecode")

    @pytest.fixture
    def reader(self):
        from ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr import (
            ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr,
        )

        return ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr()

    def _epoch(self, tmp_path, **kwargs):
        from tests.test_setup_vhlabvisspike2 import _make_epoch

        d, files = _make_epoch(tmp_path, **kwargs)
        (d / "verticalblanking.txt").unlink()  # these experiments have none
        return d, [f for f in files if not f.endswith(("verticalblanking.txt", "spike2data.smr"))]

    def test_the_epoch_ends_at_the_last_clear_time(self, reader, tmp_path):
        # triggers at 5, 15, 25 s; the last stimulus is cleared 2.5 s after its trigger
        _, files = self._epoch(tmp_path, spike2_ids=[1, 2, 3], mti_ids=[1, 2, 3])
        assert reader.t0_t1(files) == [(0.0, 27.5)]

    def test_two_photon_times_can_end_the_epoch_later(self, reader, tmp_path):
        d, files = self._epoch(tmp_path, spike2_ids=[1, 2, 3], mti_ids=[1, 2, 3])
        (d / "twophotontimes.txt").write_text("1.0\n2.0\n40.25\n")
        assert reader.t0_t1(files) == [(0.0, 40.25)]

    def test_no_stims_file_is_not_needed_for_the_duration(self, reader, tmp_path):
        d, files = self._epoch(tmp_path, spike2_ids=[1, 2, 3], mti_ids=[1, 2, 3])
        (d / "stims.mat").unlink()
        # the last frame time of the last trigger: 25 + 0.02
        assert reader.t0_t1(files) == [(0.0, 25.02)]

    def test_events_without_a_vertical_blanking_file(self, reader, tmp_path):
        _, files = self._epoch(tmp_path, spike2_ids=[1, 2, 3], mti_ids=[1, 2, 3])
        ts, d = reader.readevents_epochsamples("mk", [2], files, -np.inf, np.inf)
        np.testing.assert_allclose(ts, [5.0, 15.0, 25.0])
        ts, d = reader.readevents_epochsamples("e", [2], files, -np.inf, np.inf)
        assert len(ts) == 0 and len(d) == 0

    def test_an_epoch_spike2_did_not_record_has_no_events(self, reader, tmp_path):
        # stims.mat lists three stimuli, stimtimes.txt none
        _, files = self._epoch(tmp_path, spike2_ids=[], mti_ids=[1, 2, 3])
        with pytest.warns(UserWarning, match="No stimulus triggers"):
            ts, d = reader.readevents_epochsamples("mk", [2], files, -np.inf, np.inf)
        assert len(ts) == 0 and len(d) == 0


# ---------------------------------------------------------------------------
# small behaviour changes that came with the importer
# ---------------------------------------------------------------------------


class TestSyncChanges:
    def test_filefind_leaves_a_pair_without_a_sync_file_unlinked(self, tmp_path):
        common = str(tmp_path / "reference.txt")
        rule = ndi_time_syncrule_filefind(
            {
                "number_fullpath_matches": 1,
                "syncfilename": "vhprairieview2vhvis_spike2time.txt",
                "daqsystem1": "vhprairieview",
                "daqsystem2": "vhvis_spike2",
            }
        )

        def node(name, epoch_id):
            return {
                "objectname": name,
                "epoch_id": epoch_id,
                "underlying_epochs": {"underlying": [common]},
            }

        a, b = node("vhprairieview", "t00001"), node("vhvis_spike2", "t00001")
        for first, second in ((a, b), (b, a)):
            with pytest.warns(UserWarning, match="not synchronized by this rule"):
                assert rule.apply(first, second) == (None, None)

    def test_adding_a_rule_again_does_not_rewrite_the_syncgraph(self, tmp_path):
        session = ndi_session_dir("s", tmp_path)
        rule = ndi_time_syncrule_filematch({"number_fullpath_matches": 2})
        session.syncgraph_addrule(rule)
        before = session.database_search(ndi_query("").isa("syncgraph"))
        assert len(before) == 1
        session.syncgraph_addrule(ndi_time_syncrule_filematch({"number_fullpath_matches": 2}))
        after = session.database_search(ndi_query("").isa("syncgraph"))
        # the same document: nothing that depends on it was deleted
        assert [d.id for d in after] == [d.id for d in before]
        assert len(session.syncgraph.rules) == 1
