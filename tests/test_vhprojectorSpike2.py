"""Tests for the vhlab 'vhprojector_spike2' DAQ system.

Port of NDI-matlab tests/+ndi/+unittest/+setup/+daq/vhprojectorSpike2Test.m.

vhprojector_spike2 reads the record of a second NewStim computer that drives a
projector (stims_alt.mat), triggered by the visual stimulus computer for each
stimulus. Each projector stimulus is paired with the visual stimulus with the
same index in stimtimes.txt.

MATLAB's ndi.setup.DaqSystemConfiguration.fromLabDevice has no Python
counterpart; the tests read the same ndi_common JSON directly.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import ndi.setup
from ndi.class_registry import get_class
from ndi.common import ndi_common_PathConstants
from ndi.file.navigator.epochdir import ndi_file_navigator_epochdir
from ndi.session import ndi_session_dir
from ndi.setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2 import (
    VHLabProjectorSpike2Error,
    VHLabProjectorSpike2Warning,
)
from ndi.setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2 import (
    ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2 as Reader,
)
from ndi.setup.epoch import ndi_setup_epoch_epochprobemap_daqsystem_vhlab

ONSETS = 100 + 10.8 * np.arange(6)
IDS = [3, 1, 2, 3, 1, 2]


def lab_device(device: str) -> dict:
    p = Path(ndi_common_PathConstants.COMMON_FOLDER) / "daq_systems" / "vhlab" / f"{device}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def make_stimulus_run(session_dir: Path, run: str, with_projector: bool) -> Path:
    """A vhlab visual stimulus directory, optionally with a projector record."""
    r = session_dir / run
    r.mkdir()
    (r / "reference.txt").write_text("name\tref\ttype\nctx\t1\tsinglEC\n")
    for name in ("spike2data.smr", "stimtimes.txt", "verticalblanking.txt", "stims.mat"):
        (r / name).write_text("")
    if with_projector:
        (r / "stims_alt.mat").write_text("")
    return r


def write_stimtimes(r: Path, ids, onsets) -> str:
    f = r / "stimtimes.txt"
    f.write_text("".join(f"{i} {t:.4f} {t:.4f}\n" for i, t in zip(ids, onsets)))
    return str(f)


def write_mti(r: Path, name: str, entries) -> str:
    """Save a NewStim record; entries are (stimid, startStopTimes, frameTimes)."""
    mti = np.empty((1, len(entries)), dtype=object)
    for i, (stimid, times, frames) in enumerate(entries):
        mti[0, i] = {
            "stimid": float(stimid),
            "startStopTimes": np.asarray(times, dtype=float),
            "frameTimes": np.asarray(frames, dtype=float).reshape(-1, 1),
        }
    savemat(str(r / name), {"saveScript": np.zeros((0, 0)), "MTI2": mti, "start": 0.0})
    return str(r / name)


def make_mti(stimids, onsets):
    """A projector record: setup 0.5 s before onset, 1 s stimulus, clear 0.1 s
    after, a frame every 0.25 s."""
    return [
        (s, [t - 0.5, t, t + 1, t + 1.1], t + np.arange(0, 1, 0.25))
        for s, t in zip(stimids, onsets)
    ]


@pytest.fixture
def epoch_dir(tmp_path):
    r = tmp_path / "t00001"
    r.mkdir()
    return r


@pytest.fixture
def triggered_run(epoch_dir):
    """The visual computer triggers the projector at the start of its 0.5 s
    pre-time; the projector's own pre-time is 0.42 s, so its light comes on
    0.08 s before the visual onset. The projector's clock is 5000 s ahead."""
    vis = ONSETS - 40
    trigger = ONSETS - 0.5 + 5000
    return [
        write_stimtimes(epoch_dir, IDS, ONSETS),
        write_mti(
            epoch_dir,
            "stims_alt.mat",
            [(s, t + np.array([0, 0.42, 1.42, 1.5]), [t + 0.42]) for s, t in zip(IDS, trigger)],
        ),
        write_mti(
            epoch_dir,
            "stims.mat",
            [(s, t + np.array([-0.5, 0, 2, 5]), [t]) for s, t in zip(IDS, vis)],
        ),
    ]


def test_daq_system_configuration():
    c = lab_device("vhprojector_spike2")
    assert c["DaqReaderClass"] == "ndi.setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2"
    assert c["MetadataReaderClass"] == "ndi.daq.metadatareader.NewStimStims"
    assert c["FileParameters"] == [
        "reference.txt",
        "stimtimes.txt",
        "stims_alt.mat",
        "stims.mat",
        "spike2data.smr",
    ]
    assert c["EpochProbeMapFileParameters"] == "stims_alt.mat"
    assert get_class(c["DaqReaderClass"]) is Reader


def test_epochs_only_where_projector_ran(tmp_path):
    make_stimulus_run(tmp_path, "t00001", True)
    make_stimulus_run(tmp_path, "t00002", False)
    S = ndi_session_dir("projexp", str(tmp_path))
    nav = ndi_file_navigator_epochdir(S, list(lab_device("vhprojector_spike2")["FileParameters"]))
    groups = nav.selectfilegroups_disk()
    assert len(groups) == 1
    # MATLAB checks epochid == 't00001'; the Python stock epochdir names
    # epochs 'epoch_<md5>' (a recorded divergence), so check the directory.
    assert {Path(f).parent.name for f in groups[0]} == {"t00001"}


def test_shares_files_with_vhvis_spike2(tmp_path):
    # The default filematch rule (2 shared files) puts the projector and the
    # visual stimulus computer on the same clock.
    make_stimulus_run(tmp_path, "t00001", True)
    S = ndi_session_dir("projexp", str(tmp_path))
    g_proj, g_vis = (
        ndi_file_navigator_epochdir(
            S, list(lab_device(d)["FileParameters"])
        ).selectfilegroups_disk()
        for d in ("vhprojector_spike2", "vhvis_spike2")
    )
    assert len(g_proj) == 1
    assert len(g_vis) == 1
    assert len(set(g_proj[0]) & set(g_vis[0])) >= 2


def test_vhlab_session_has_vhprojector_spike2(tmp_path):
    make_stimulus_run(tmp_path, "t00001", True)
    S = ndi_session_dir("projexp", str(tmp_path))
    ndi.setup.vhlab(S)
    d = S.daqsystem_load(name="^vhprojector_spike2$")
    d = d[0] if isinstance(d, list) else d
    assert isinstance(d.daqreader, Reader)
    assert len(d.filenavigator.selectfilegroups_disk()) == 1


def test_probe_map_from_stims_alt(tmp_path):
    (tmp_path / "subject.txt").write_text("ferret_313.1366@vhlab.org\n")
    r = make_stimulus_run(tmp_path, "t00001", True)
    epm = ndi_setup_epoch_epochprobemap_daqsystem_vhlab.from_file(str(r / "stims_alt.mat"))
    assert len(epm) == 7
    assert epm[0].name == "vhprojector_spike2"
    assert epm[0].type == "stimulator"
    assert epm[0].subjectstring == "ferret_313.1366@vhlab.org"
    assert epm[1].devicestring == "vhprojector_spike2:mk2"


def test_projector_events_are_paired_with_visual_triggers(epoch_dir):
    # the projector's clock is 5000 s ahead and runs slow by 1 part in 10^4;
    # its 4th stimulus started 0.9 s after its trigger
    late = np.array([0, 0, 0, 0.9, 0, 0])
    alt = (ONSETS + late + 5000) * (1 - 1e-4)
    files = [
        write_stimtimes(epoch_dir, IDS, ONSETS),
        write_mti(epoch_dir, "stims_alt.mat", make_mti(IDS, alt)),
    ]
    with pytest.warns(VHLabProjectorSpike2Warning):
        ev, epoch_name = Reader.projectorEvents(files)
    k = 1 / (1 - 1e-4)  # durations are measured on the projector's (slow) clock
    assert epoch_name == "t00001"
    np.testing.assert_allclose(ev["onset"], ONSETS + late, atol=1e-6)
    np.testing.assert_allclose(ev["offset"], ONSETS + late + k, atol=1e-6)
    np.testing.assert_allclose(ev["setup"], ONSETS + late - 0.5 * k, atol=1e-6)
    np.testing.assert_allclose(ev["clear"], ONSETS + late + 1.1 * k, atol=1e-6)
    np.testing.assert_array_equal(ev["stimid"], IDS)
    np.testing.assert_allclose(ev["residual"], -late, atol=1e-6)
    np.testing.assert_allclose(ev["clockFit"][0], k, rtol=1e-9)
    assert len(ev["frames"]) == 24
    np.testing.assert_allclose(
        ev["frames"][12:16], ONSETS[3] + 0.9 + k * np.arange(0, 1, 0.25), atol=1e-6
    )


def test_projector_is_placed_by_its_trigger(triggered_run):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev, _ = Reader.projectorEvents(triggered_run)
    assert ev["anchor"] == "trigger"
    np.testing.assert_allclose(ev["onset"], ONSETS - 0.08, atol=1e-6)
    np.testing.assert_allclose(ev["offset"], ONSETS + 0.92, atol=1e-6)
    np.testing.assert_allclose(ev["residual"], np.zeros(6), atol=1e-6)

    # without the visual record, the onsets are put on the visual onsets
    with pytest.warns(VHLabProjectorSpike2Warning) as record:
        ev, _ = Reader.projectorEvents(triggered_run[:2])
    assert record[0].message.identifier.endswith(":vhlabprojectorspike2:NoVisualRecord")
    assert ev["anchor"] == "onset"
    np.testing.assert_allclose(ev["onset"], ONSETS, atol=1e-6)


def test_clock_fit_ignores_late_stimuli():
    spike2 = np.arange(21) * 10.8
    alt = spike2 + 3
    alt[0] += 9.3  # the first stimulus started 9.3 s late
    p, residual = Reader.fitClock(alt, spike2)
    np.testing.assert_allclose(p, [1, -3], atol=1e-9)
    np.testing.assert_allclose(residual[0], -9.3, atol=1e-9)
    np.testing.assert_allclose(residual[1:], np.zeros(20), atol=1e-9)


def test_clock_fit_of_few_stimuli():
    # MATLAB's special cases: no pairs, and one pair (rate 1)
    p, residual = Reader.fitClock([], [])
    np.testing.assert_array_equal(p, [1, 0])
    assert len(residual) == 0
    p, residual = Reader.fitClock([10.0], [4.0])
    np.testing.assert_array_equal(p, [1, -6])
    np.testing.assert_array_equal(residual, [0])
    with pytest.raises(ValueError):
        Reader.fitClock([1.0, 2.0], [1.0, 2.0], tolerance=0)


def test_clock_fit_warns_when_most_stimuli_are_off_the_line():
    spike2 = np.arange(5) * 10.0
    with pytest.warns(VHLabProjectorSpike2Warning, match="of 5 projector stimuli") as record:
        Reader.fitClock(spike2 + np.array([0, 1.0, -2.0, 4.0, -8.0]), spike2)
    assert record[0].message.identifier.endswith(":PoorClockFit")


def test_mismatched_projector_record_is_an_error(epoch_dir):
    files = [write_stimtimes(epoch_dir, [3, 1], [100.0, 105.0]), str(epoch_dir / "stims_alt.mat")]
    # one presentation too many
    write_mti(epoch_dir, "stims_alt.mat", make_mti([3, 1, 2], [1, 2, 3]))
    with pytest.raises(VHLabProjectorSpike2Error) as exc:
        Reader.projectorEvents(files)
    assert exc.value.identifier == (
        "ndi:setup:daq:reader:mfdaq:stimulus:vhlabprojectorspike2:CountMismatch"
    )
    # the stimuli in a different order
    write_mti(epoch_dir, "stims_alt.mat", make_mti([1, 3], [1, 2]))
    with pytest.raises(VHLabProjectorSpike2Error, match="number 1 does not line up") as exc:
        Reader.projectorEvents(files)
    assert exc.value.identifier.endswith(":StimulusMismatch")
    with pytest.raises(VHLabProjectorSpike2Error) as exc:
        Reader.projectorEvents(files[:1])
    assert exc.value.identifier.endswith(":MissingFiles")


def test_mapping_files_apply_to_both_records(triggered_run, epoch_dir):
    # Spike2 saw a spurious first trigger, and missed the last stimulus
    write_stimtimes(epoch_dir, [99, *IDS[:5]], [50.0, *ONSETS[:5]])
    (epoch_dir / "stimtimes2stimtimes_mapping.txt").write_text("2\n3\n4\n5\n6\n")
    (epoch_dir / "mti2stimtimes_mapping.txt").write_text("1\n2\n3\n4\n5\nNaN\n")
    ev, _ = Reader.projectorEvents(triggered_run)
    assert ev["anchor"] == "trigger"
    np.testing.assert_allclose(ev["onset"], ONSETS[:5] - 0.08, atol=1e-6)


def test_read_events(triggered_run):
    reader = Reader()
    on, off = ONSETS - 0.08, ONSETS + 0.92
    ts, d = reader.readevents_epochsamples("mk", [1], triggered_run, -np.inf, np.inf)
    np.testing.assert_allclose(ts, np.column_stack([on, off]).ravel(), atol=1e-6)
    np.testing.assert_array_equal(d, [1, -1] * 6)
    ts, d = reader.readevents_epochsamples("mk", [2], triggered_run, 105, 130)
    np.testing.assert_allclose(ts, on[1:3], atol=1e-6)
    np.testing.assert_array_equal(d, IDS[1:3])
    tss, ds = reader.readevents_epochsamples(
        ["mk", "e", "e", "e"], [3, 1, 2, 3], triggered_run, -np.inf, np.inf
    )
    np.testing.assert_allclose(tss[0][:2], [ONSETS[0] - 0.5, ONSETS[0] + 1], atol=1e-6)
    np.testing.assert_allclose(tss[1], on, atol=1e-6)
    assert len(tss[2]) == 0
    np.testing.assert_allclose(tss[3], ONSETS - 0.5, atol=1e-6)
    np.testing.assert_array_equal(ds[1], np.ones(6))
    with pytest.raises(VHLabProjectorSpike2Error, match="mk4"):
        reader.readevents_epochsamples_native("mk", [4], triggered_run, -np.inf, np.inf)


def test_read_stimtimes_reads_as_sscanf_does(tmp_path):
    # lines with fewer than 2 numbers are skipped; reading stops at text
    f = tmp_path / "stimtimes.txt"
    f.write_text("3 100.5 100.6\n\n7\n1\t1.05e2 frame\nnotes 1 2\n2 110 # 5\n")
    stimid, stimtimes = Reader.readStimtimes(f)
    np.testing.assert_array_equal(stimid, [3, 1, 2])
    np.testing.assert_array_equal(stimtimes, [100.5, 105, 110])
