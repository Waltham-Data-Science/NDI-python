"""The classes a stored DAQ system names are the ones it is loaded with.

A DAQ system loaded from a session builds each metadata reader from the class
in its document (``ndi_daqmetadatareader_class``), and its file navigator
builds probe maps with ``epochprobemap_class``. Both names used to be ignored.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy.io import savemat

import ndi.setup
from ndi.class_registry import get_class
from ndi.daq.metadatareader import (
    ndi_daq_metadatareader,
    ndi_daq_metadatareader_NewStimStims,
    ndi_daq_metadatareader_NielsenLabStims,
    ndi_daq_metadatareader_VHAudreyBPod,
)
from ndi.epoch.epochprobemap_daqsystem import ndi_epoch_epochprobemap__daqsystem
from ndi.file.navigator import ndi_file_navigator
from ndi.session import ndi_session_dir
from ndi.setup.epoch import ndi_setup_epoch_epochprobemap_daqsystem_vhlab as VhlabMap
from tests.test_newstim_stims import grating, save, script

TABLE = "name\treference\ttype\tdevicestring\tsubjectstring\n"


@pytest.fixture
def vhlab_session(tmp_path):
    """One epoch of a two-computer NewStim run in a vhlab session."""
    (tmp_path / "subject.txt").write_text("ferret_1@vhlab.org\n")
    r = tmp_path / "t00001"
    r.mkdir()
    (r / "reference.txt").write_text("name\tref\ttype\nctx\t1\tsingleEC\n")
    for name in ("spike2data.smr", "stimtimes.txt", "verticalblanking.txt"):
        (r / name).write_text("")
    save(r / "stims.mat", script(grating(30), grating(60)))
    save(r / "stims_alt.mat", script(grating(120)))
    session = ndi_session_dir("vhtest", str(tmp_path))
    ndi.setup.vhlab(session)
    return session


SYSTEMS = [("vhvis_spike2", [30, 60]), ("vhprojector_spike2", [120])]


class TestVhlabSession:
    @pytest.mark.parametrize(("name", "angles"), SYSTEMS)
    def test_metadata_is_read_with_the_stored_class(self, vhlab_session, name, angles):
        daq = vhlab_session.daqsystem_load(name=f"^{name}$")
        (reader,) = daq.daqmetadatareaders
        assert type(reader) is ndi_daq_metadatareader_NewStimStims
        assert [p["angle"] for p in daq.getmetadata(1)] == angles

    @pytest.mark.parametrize(("name", "angles"), SYSTEMS)
    def test_the_probe_map_gives_a_stimulator(self, vhlab_session, name, angles):
        nav = vhlab_session.daqsystem_load(name=f"^{name}$").filenavigator
        maps = nav.getepochprobemap(1)
        assert all(type(m) is VhlabMap for m in maps)
        assert {(m.name, m.reference, m.type, m.subjectstring) for m in maps} == {
            (name, 1, "stimulator", "ferret_1@vhlab.org")
        }
        assert [m.devicestring for m in maps] == [
            f"{name}:{c}" for c in ("mk1", "mk2", "mk3", "e1", "e2", "e3", "md1")
        ]

    @pytest.mark.parametrize(("name", "angles"), SYSTEMS)
    def test_the_daq_system_finds_its_stimulator_probe(
        self, vhlab_session, name, angles, monkeypatch
    ):
        daq = vhlab_session.daqsystem_load(name=f"^{name}$")
        # reading the recording's length needs the sonpipe program
        monkeypatch.setattr(type(daq.daqreader), "t0_t1", lambda self, files: [(0.0, 1.0)])
        (probe,) = daq.getprobes()
        assert (probe["name"], probe["reference"], probe["type"]) == (name, 1, "stimulator")

    @pytest.mark.parametrize(("name", "angles"), SYSTEMS)
    def test_ingested_epochs_keep_parameters_and_probe_map(self, vhlab_session, name, angles):
        daq = vhlab_session.daqsystem_load(name=f"^{name}$")
        nav = daq.filenavigator
        before = nav.getepochprobemap(1)
        files, epoch_id = nav.getepochfiles(1)
        (reader,) = daq.daqmetadatareaders
        vhlab_session.database_add(nav.ingest())
        doc = reader.ingest_epochfiles(files, epoch_id)
        vhlab_session.database_add(doc.set_session_id(vhlab_session.id()))

        # Reopened, since a session remembers that it had no ingested epochs.
        daq = ndi_session_dir("vhtest", str(vhlab_session.path)).daqsystem_load(name=f"^{name}$")
        nav = daq.filenavigator
        nav.selectfilegroups_disk = lambda: []  # the raw files are gone
        assert nav.isingested(nav.getepochfiles(1)[0])
        assert [p["angle"] for p in daq.getmetadata(1)] == angles
        after = nav.getepochprobemap(1)
        assert after == before
        assert all(type(m) is VhlabMap for m in after)

    def test_a_missing_subject_file_is_an_error(self, vhlab_session, tmp_path):
        (tmp_path / "subject.txt").unlink()
        nav = vhlab_session.daqsystem_load(name="^vhvis_spike2$").filenavigator
        with pytest.raises(FileNotFoundError, match="subject.txt"):
            nav.getepochprobemap(1)


@pytest.mark.parametrize(
    ("lab", "system", "cls"),
    [
        ("vhlab", "vhajbpod_np", ndi_daq_metadatareader_VHAudreyBPod),
        ("kjnielsenlab", "nielsen_vis", ndi_daq_metadatareader_NielsenLabStims),
    ],
)
def test_other_labs_readers(tmp_path, lab, system, cls):
    session = ndi_session_dir("labtest", str(tmp_path))
    ndi.setup.lab(session, lab)
    daq = session.daqsystem_load(name=f"^{system}$")
    assert [type(r) for r in daq.daqmetadatareaders] == [cls]


def test_every_configured_class_is_registered():
    from pathlib import Path

    from ndi.common import ndi_common_PathConstants

    root = Path(ndi_common_PathConstants.COMMON_FOLDER) / "daq_systems"
    names = set()
    for f in root.rglob("*.json"):
        config = json.loads(f.read_text(encoding="utf-8"))
        for key in ("MetadataReaderClass", "EpochProbeMapClass"):
            value = config.get(key) or []
            names.update([value] if isinstance(value, str) else value)
    # angelucci_visstim cannot be loaded: its DAQ reader is not ported either
    unported = {"ndi.setup.daq.metadatareader.AngelucciStims"}
    assert {n for n in names if get_class(n) is None} == unported


def test_unknown_metadata_reader_class_warns(tmp_path):
    from ndi.daq.system import _metadatareader_from_document
    from ndi.document import ndi_document

    doc = ndi_document(
        "daq/daqmetadatareader",
        **{"daqmetadatareader.ndi_daqmetadatareader_class": "ndi.nosuch.Reader"},
    )
    with pytest.warns(UserWarning, match="ndi.nosuch.Reader"):
        reader = _metadatareader_from_document(None, doc)
    assert type(reader) is ndi_daq_metadatareader


class TestNavigatorProbeMapClass:
    def _nav(self, tmp_path, cls):
        r = tmp_path / "t00001"
        r.mkdir()
        (r / "data.rhd").write_text("")
        (r / "epochprobemap.txt").write_text(TABLE + "ctx\t1\tn-trode\tintan1:ai1-4\ta@b.c\n")
        return ndi_file_navigator(
            ndi_session_dir("navtest", str(tmp_path)),
            ["data.rhd", "epochprobemap.txt"],
            cls,
            ["epochprobemap.txt"],
        )

    def test_table_entries_have_the_named_class(self, tmp_path):
        epm = self._nav(tmp_path, "ndi.epoch.epochprobemap_daqsystem").getepochprobemap(1)
        assert type(epm) is ndi_epoch_epochprobemap__daqsystem
        assert epm.daqsystemstring.channel_list("ai") == [1, 2, 3, 4]
        assert len({epm, epm}) == 1  # still hashable, like its base class

    def test_unknown_class_warns_and_reads_the_table(self, tmp_path):
        with pytest.warns(UserWarning, match="ndi.nosuch.map"):
            epm = self._nav(tmp_path, "ndi.nosuch.map").getepochprobemap(1)
        assert epm.name == "ctx"

    def test_default_class_does_not_warn(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nav = self._nav(tmp_path, "ndi.epoch.ndi_epoch_epochprobemap")
            assert nav.getepochprobemap(1).name == "ctx"


class TestVhlabEpochFiles:
    """The forms of epochprobemap_daqsystem_vhlab, by file name."""

    def _file(self, tmp_path, name, body="", reference=None):
        (tmp_path / "subject.txt").write_text("s@vhlab.org\n")
        r = tmp_path / "t00001"
        r.mkdir()
        (r / name).write_text(body)
        if reference is not None:
            (r / "reference.txt").write_text("name\tref\ttype\n" + reference)
        return str(r / name)

    def test_taste_sync(self, tmp_path):
        (epm,) = VhlabMap.from_file(self._file(tmp_path, "vhtaste_sync.txt"))
        assert (epm.name, epm.type, epm.devicestring) == (
            "vhtaste_sync",
            "event",
            "vhtaste_sync:dep1",
        )

    @pytest.mark.parametrize(("intan", "device"), [(True, "vhtaste_bpod"), (False, "vhajbpod_np")])
    def test_trigger_log(self, tmp_path, intan, device):
        """subject.txt is two directories up; a .rhd one up means vhtaste_bpod."""
        (tmp_path / "subject.txt").write_text("s@vhlab.org\n")
        d = tmp_path / "run" / "bpod"
        d.mkdir(parents=True)
        if intan:
            (tmp_path / "run" / "data.rhd").write_text("")
        f = d / "x_stimulus_triggers_log.tsv"
        f.write_text("")
        maps = VhlabMap.from_file(str(f))
        assert [m.devicestring for m in maps] == [
            f"{device}:{c}" for c in ("mk1", "mk2", "mk3", "e1", "e2", "md1")
        ]

    @pytest.mark.parametrize("channels", ["1 2 3 7", "[1 2 3 7]", "1,2,3,7", "1:3 7"])
    def test_channelgrouping(self, tmp_path, channels):
        f = self._file(
            tmp_path,
            "vhintan_channelgrouping.txt",
            f"name\tref\tchannel_list\nctx\t1\t{channels}\n",
            "ctx\t1\tsingleEC\n",
        )
        (epm,) = VhlabMap.from_file(f)
        assert (epm.name, epm.reference, epm.type) == ("ctx", 1, "n-trode")
        assert epm.devicestring == "vhintan:ai1-3,7"

    def test_channelgrouping_through_the_navigator(self, tmp_path):
        self._file(
            tmp_path,
            "vhintan_channelgrouping.txt",
            "name\tref\tchannel_list\nctx\t1\t1 2\n",
            "ctx\t1\tntrode\n",
        )
        nav = ndi_file_navigator(
            ndi_session_dir("navtest", str(tmp_path)),
            ["reference.txt", "vhintan_channelgrouping.txt"],
            VhlabMap.NDI_EPOCHPROBEMAP_CLASS,
            ["vhintan_channelgrouping.txt"],
        )
        assert nav.getepochprobemap(1).devicestring == "vhintan:ai1-2"

    def test_reference_rows_are_matched_as_in_matlab(self, tmp_path):
        """Suspected MATLAB bug, copied: see _reference_type."""
        body = "name\tref\tchannel_list\n{}\t{}\t1\n"
        f = self._file(
            tmp_path,
            "vhspike2_channelgrouping.txt",
            body.format("ctx", 2),
            "ctx\t1\tn-trode\nctx\t2\tpatch\n",
        )
        # row 2 matches, and the type of row 1 is used
        assert VhlabMap.from_file(f)[0].type == "n-trode"
        # one row matches both, and it is an error
        (tmp_path / "t00001" / "reference.txt").write_text(
            "name\tref\ttype\nctx\t1\tn-trode\nlgn\t2\tn-trode\n"
        )
        with pytest.raises(ValueError, match="exclusive match"):
            VhlabMap.from_file(f)

    def test_unknown_device_rejected(self, tmp_path):
        f = self._file(tmp_path, "vhother_channelgrouping.txt", "x\n")
        with pytest.raises(ValueError, match="VHDEVICENAME must be one of"):
            VhlabMap.from_file(f)

    def test_invalid_subject_rejected(self, tmp_path):
        f = self._file(tmp_path, "stimtimes.txt")
        (tmp_path / "subject.txt").write_text("no at sign\n")
        with pytest.raises(ValueError, match="not a valid subject id"):
            VhlabMap.from_file(f)


def _cell(*values):
    c = np.empty((1, len(values)), dtype=object)
    for i, v in enumerate(values):
        c[0, i] = v
    return c


class TestNielsenLabFile:
    """From extractStimulusParametersTest.m (testParametersCombineAllSources)."""

    def _write(self, tmp_path, symbols=("ori",)):
        conds = _cell(
            *(
                {
                    "symbol": _cell(*symbols),
                    "val": _cell(float(ori)),
                    "repeats": _cell({"trialno": float(i + 1)}),
                }
                for i, ori in enumerate((0, 90))
            )
        )
        analyzer = {
            "M": {"screenDistance": 25.0},
            "P": {"param": _cell(_cell("contrast", "float", 1.0), _cell("sf", "float", 0.5))},
            "loops": {"conds": conds},
        }
        f = tmp_path / "u000_001.analyzer"
        with open(f, "wb") as fid:
            savemat(fid, {"Analyzer": analyzer})
        return str(f)

    def test_parameters_combine_all_sources(self, tmp_path):
        reader = ndi_daq_metadatareader_NielsenLabStims(r"(.*)\.analyzer\>")
        p = reader.readmetadata([self._write(tmp_path)])
        assert p == [
            {"screenDistance": 25, "contrast": 1, "sf": 0.5, "ori": 0},
            {"screenDistance": 25, "contrast": 1, "sf": 0.5, "ori": 90},
        ]
        json.dumps(p)  # ingestion writes the parameters to JSON

    def test_a_bad_file_is_named_in_the_error(self, tmp_path):
        f = self._write(tmp_path, symbols=("ori", "extra"))
        with pytest.raises(ValueError, match="matching length.*u000_001.analyzer"):
            ndi_daq_metadatareader_NielsenLabStims().readmetadatafromfile(f)


def test_bpod_file(tmp_path):
    S = {"DelayB4NextStim": 1, "WashDuration": 2, "InterStimTime": 3, "WaterSolenoidNum": 8}
    for k in range(1, 7):
        S |= {f"Sol{k}": 1, f"Sol{k}Valve": k, f"Stim{k}OpenDuration": 0.1 * k}
        S[f"Sol{k}_Tastant"] = "water" if k == 2 else "NaCl"
    f = tmp_path / "x_summary_log.json"
    f.write_text(json.dumps(S))
    p = ndi_daq_metadatareader_VHAudreyBPod(r"(.*)\.json").readmetadata([str(f)])
    assert [q["stimid"] for q in p] == [1, 2, 3, 4, 5, 6, 7]
    assert [q["isblank"] for q in p] == [0, 1, 0, 0, 0, 0, 0]
    assert p[2]["solenoidOpenDuration"] == pytest.approx(0.3)
    assert p[6]["tastant"] == "Water"
    assert p[6]["solenoidValve"] == 8
    assert p[6]["solenoidOpenDuration"] == 2
