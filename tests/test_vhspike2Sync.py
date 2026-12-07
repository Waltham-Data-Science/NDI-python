"""Tests for the vhlab 'vhspike2_sync' DAQ system and the 'sync' probe type.

Port of NDI-matlab tests/+ndi/+unittest/+setup/+daq/vhspike2SyncTest.m.

vhspike2_sync is a second logical DAQ system on the Spike2 file of a vhlab
visual stimulus epoch (t0000N/spike2data.smr). It has an epoch only where the
experimenter has written an epochprobemap.txt naming the sync channel, e.g.

  name   reference   type   devicestring        subjectstring
  sync   1           sync   vhspike2_sync:ai2   ferret_400.1686@vhlab.org

MATLAB's ndi.setup.DaqSystemConfiguration.fromLabDevice has no Python
counterpart; the tests read the same ndi_common JSON directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ndi.setup
from ndi.common import ndi_common_PathConstants
from ndi.daq.daqsystemstring import ndi_daq_daqsystemstring
from ndi.file.navigator import ndi_file_navigator
from ndi.file.navigator.epochdir import ndi_file_navigator_epochdir
from ndi.probe import initProbeTypeMap
from ndi.session import ndi_session_dir

SYNC_EPM = (
    "name\treference\ttype\tdevicestring\tsubjectstring\n"
    "sync\t1\tsync\tvhspike2_sync:ai2\tferret_400.1686@vhlab.org\n"
)


def lab_device(lab: str, device: str) -> dict:
    p = Path(ndi_common_PathConstants.COMMON_FOLDER) / "daq_systems" / lab / f"{device}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def write_text(path: Path, txt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8")


def make_stimulus_run(session_dir: Path, run: str, with_sync_probe_map: bool) -> None:
    """A vhlab visual stimulus directory, optionally with a vhspike2_sync
    epochprobemap.txt."""
    r = session_dir / run
    write_text(r / "reference.txt", "name\tref\ttype\nctx\t1\tsinglEC\n")
    for name in (
        "spike2data.smr",
        "stimtimes.txt",
        "verticalblanking.txt",
        "stims.mat",
        "vhintan_channelgrouping.txt",
    ):
        write_text(r / name, "")
    if with_sync_probe_map:
        write_text(r / "epochprobemap.txt", SYNC_EPM)


@pytest.fixture
def session_dir(tmp_path):
    d = tmp_path / "syncexp"
    d.mkdir()
    return d


def test_daq_system_configuration():
    c = lab_device("vhlab", "vhspike2_sync")
    assert c["DaqReaderClass"] == "ndi.daq.reader.mfdaq.cedspike2"
    assert c["EpochProbeMapClass"] == "ndi.epoch.epochprobemap_daqsystem"
    assert c["FileParameters"] == ["reference.txt", "spike2data.smr", "epochprobemap.txt"]
    assert c["EpochProbeMapFileParameters"] == "epochprobemap.txt"


def test_epochs_only_where_sync_is_declared(session_dir):
    # A stimulus run with an epochprobemap.txt is a vhspike2_sync epoch; one
    # without (e.g., a vision-only day) is not.
    make_stimulus_run(session_dir, "t00001", True)
    make_stimulus_run(session_dir, "t00002", False)

    S = ndi_session_dir("syncexp", str(session_dir))
    c = lab_device("vhlab", "vhspike2_sync")
    nav = ndi_file_navigator_epochdir(S, list(c["FileParameters"]))
    groups = nav.selectfilegroups_disk()

    assert len(groups) == 1
    # MATLAB checks epochid == 't00001'; the Python stock epochdir names
    # epochs 'epoch_<md5>' (a recorded divergence), so check the directory.
    assert {Path(f).parent.name for f in groups[0]} == {"t00001"}


def test_shares_two_files_with_vhvis_spike2(session_dir):
    # The default filematch rule (2 shared files) puts vhspike2_sync and
    # vhvis_spike2 on the same clock, so the sync rule's mapping reaches the
    # stimulus epochs.
    make_stimulus_run(session_dir, "t00001", True)
    S = ndi_session_dir("syncexp", str(session_dir))

    c_sync = lab_device("vhlab", "vhspike2_sync")
    c_vis = lab_device("vhlab", "vhvis_spike2")
    g_sync = ndi_file_navigator_epochdir(S, list(c_sync["FileParameters"])).selectfilegroups_disk()
    g_vis = ndi_file_navigator_epochdir(S, list(c_vis["FileParameters"])).selectfilegroups_disk()
    assert len(g_sync) == 1
    assert len(g_vis) == 1
    assert len(set(g_sync[0]) & set(g_vis[0])) >= 2


def test_vhlab_session_has_vhspike2_sync(session_dir):
    make_stimulus_run(session_dir, "t00001", True)
    S = ndi_session_dir("syncexp", str(session_dir))
    ndi.setup.vhlab(S)
    d = S.daqsystem_load(name="^vhspike2_sync$")
    assert d
    if isinstance(d, list):
        d = d[0]
    assert len(d.filenavigator.selectfilegroups_disk()) == 1


def test_sync_probe_type():
    m = initProbeTypeMap()
    assert "sync" in m
    assert m["sync"] == "ndi.probe.timeseries.mfdaq"


def test_sync_probe_map_line_parses(session_dir):
    f = session_dir / "epochprobemap.txt"
    write_text(f, SYNC_EPM)
    # MATLAB reads the file with ndi.epoch.epochprobemap_daqsystem(f); in
    # Python the header-aware reader is the navigator's.
    epm = ndi_file_navigator._load_epochprobemap_file(str(f))
    epm = epm if isinstance(epm, list) else [epm]
    assert len(epm) == 1
    assert epm[0].type == "sync"
    ds = ndi_daq_daqsystemstring.parse(epm[0].devicestring)
    assert ds.devicename == "vhspike2_sync"
    assert ds.channellist[0] == 2
