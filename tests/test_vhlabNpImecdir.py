"""Tests for ndi.setup.file.navigator.vhlab_np_imecdir and the vhlab
'vhneuropixelsGLX_spike2' DAQ system that uses it.

Port of NDI-matlab
tests/+ndi/+unittest/+setup/+file/+navigator/vhlabNpImecdirTest.m.

Each test builds a small session directory of empty placeholder files laid
out like a SpikeGLX recording and checks which epochs are found.

  "vision rig" layout (vhneuropixelsGLX_spike2): probe files in a
      *_gN/*_gN_imec0/ subdirectory
  "other rig" layout (vhneuropixelsGLX): probe files at the top of *_gN/

MATLAB's ndi.setup.DaqSystemConfiguration.fromLabDevice has no Python
counterpart; the tests read the same ndi_common JSON directly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import ndi.setup
from ndi.common import ndi_common_PathConstants
from ndi.file.navigator.epochdir import ndi_file_navigator_epochdir
from ndi.session import ndi_session_dir
from ndi.setup.file.navigator import ndi_setup_file_navigator_vhlab_np_imecdir

PATTERNS = [
    r".*\.imec0\.ap\.bin$",
    r".*\.imec0\.ap\.meta$",
    r".*\.nidq\.meta$",
    r"^epochprobemap\.txt$",
]


def lab_device(lab: str, device: str) -> dict:
    p = Path(ndi_common_PathConstants.COMMON_FOLDER) / "daq_systems" / lab / f"{device}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def make_vision_run(session_dir: Path, run: str) -> None:
    """A SpikeGLX run with the probe in RUN_imec0/."""
    r = session_dir / run
    stem = f"{run}_t0"
    touch(r / f"{stem}.nidq.bin")
    touch(r / f"{stem}.nidq.meta")
    touch(r / "epochprobemap.txt")
    touch(r / "reference.txt")
    touch(r / f"{run}_imec0" / f"{stem}.imec0.ap.bin")
    touch(r / f"{run}_imec0" / f"{stem}.imec0.ap.meta")


def make_other_rig_run(session_dir: Path, run: str) -> None:
    """A SpikeGLX run with the probe files at the top."""
    r = session_dir / run
    stem = f"{run}_t0"
    touch(r / f"{stem}.nidq.bin")
    touch(r / f"{stem}.nidq.meta")
    touch(r / "epochprobemap.txt")
    touch(r / f"{stem}.imec0.ap.bin")
    touch(r / f"{stem}.imec0.ap.meta")


@pytest.fixture
def session_dir(tmp_path):
    d = tmp_path / "npexp"
    d.mkdir()
    return d


def _nav(session_dir: Path):
    S = ndi_session_dir("npexp", str(session_dir))
    return ndi_setup_file_navigator_vhlab_np_imecdir(S, PATTERNS)


def test_vision_layout_forms_one_epoch_per_run(session_dir):
    make_vision_run(session_dir, "Epoch1_g0")
    make_vision_run(session_dir, "Epoch12_g1")
    # Kilosort output inside the imec directory is ignored
    touch(session_dir / "Epoch1_g0" / "Epoch1_g0_imec0" / "spike_times.npy")
    touch(session_dir / "Epoch1_g0" / "Epoch1_g0_imec0" / "rez2.mat")
    # Spike2 stimulus directories and an empty directory are not epochs
    touch(session_dir / "t00001" / "spike2data.smr")
    touch(session_dir / "t00001" / "reference.txt")
    (session_dir / "kilosort").mkdir()
    touch(session_dir / "subject.txt")

    nav = _nav(session_dir)
    groups = nav.selectfilegroups_disk()

    assert len(groups) == 2
    ids = [nav.epochid(1, g) for g in groups]
    assert sorted(ids) == sorted(["Epoch1_g0", "Epoch12_g1"])

    g = groups[ids.index("Epoch1_g0")]
    names = sorted(os.path.basename(f) for f in g)
    assert names == sorted(
        [
            "Epoch1_g0_t0.nidq.meta",
            "epochprobemap.txt",
            "Epoch1_g0_t0.imec0.ap.bin",
            "Epoch1_g0_t0.imec0.ap.meta",
        ]
    )
    # files from the run directory come first, so the stock first-file-based
    # bookkeeping sees the run directory
    assert os.path.dirname(g[0]) == os.path.join(nav.path(), "Epoch1_g0")


def test_other_rig_layout_is_not_claimed(session_dir):
    # Probe files at the top of the run directory belong to vhneuropixelsGLX
    make_other_rig_run(session_dir, "Epoch1_g0")
    assert _nav(session_dir).selectfilegroups_disk() == []


def test_layouts_are_mutually_exclusive(session_dir):
    # In a session with both layouts, the stock epochdir navigator with the
    # vhneuropixelsGLX patterns finds only the other-rig run and
    # vhlab_np_imecdir finds only the vision-rig run.
    make_vision_run(session_dir, "Vis1_g0")
    make_other_rig_run(session_dir, "Other1_g0")
    S = ndi_session_dir("npexp", str(session_dir))

    vis_nav = ndi_setup_file_navigator_vhlab_np_imecdir(S, PATTERNS)
    vis_groups = vis_nav.selectfilegroups_disk()
    assert len(vis_groups) == 1
    assert vis_nav.epochid(1, vis_groups[0]) == "Vis1_g0"

    glx = lab_device("vhlab", "vhneuropixelsGLX")
    glx_nav = ndi_file_navigator_epochdir(S, list(glx["FileParameters"]))
    glx_groups = glx_nav.selectfilegroups_disk()
    assert len(glx_groups) == 1
    # MATLAB checks epochid == 'Other1_g0'; the Python stock epochdir names
    # epochs 'epoch_<md5>' (a recorded divergence), so check the directory.
    assert {os.path.basename(os.path.dirname(f)) for f in glx_groups[0]} == {"Other1_g0"}


def test_incomplete_run_is_skipped(session_dir):
    # A run missing the probe .meta file is not an epoch.
    make_vision_run(session_dir, "Epoch1_g0")
    (session_dir / "Epoch1_g0" / "Epoch1_g0_imec0" / "Epoch1_g0_t0.imec0.ap.meta").unlink()
    assert _nav(session_dir).selectfilegroups_disk() == []


def test_non_imec_subdirectory_is_ignored(session_dir):
    # Probe files in a subdirectory that is not *_imecN do not count.
    r = session_dir / "Epoch1_g0"
    touch(r / "Epoch1_g0_t0.nidq.meta")
    touch(r / "epochprobemap.txt")
    touch(r / "catgt_out" / "Epoch1_g0_t0.imec0.ap.bin")
    touch(r / "catgt_out" / "Epoch1_g0_t0.imec0.ap.meta")
    assert _nav(session_dir).selectfilegroups_disk() == []


def test_hidden_files_are_skipped(session_dir):
    # macOS '._' AppleDouble files must not be added to the epoch.
    make_vision_run(session_dir, "Epoch1_g0")
    touch(session_dir / "Epoch1_g0" / "._Epoch1_g0_t0.nidq.meta")
    touch(session_dir / "Epoch1_g0" / "Epoch1_g0_imec0" / "._Epoch1_g0_t0.imec0.ap.bin")
    groups = _nav(session_dir).selectfilegroups_disk()
    assert len(groups) == 1
    assert len(groups[0]) == 4
    assert not any((os.sep + "._") in f for f in groups[0])


def test_rundirname():
    s = os.path.join(os.sep, "data", "sess")
    rundirname = ndi_setup_file_navigator_vhlab_np_imecdir.rundirname
    f = os.path.join(s, "Epoch3_g0", "Epoch3_g0_imec0", "x.imec0.ap.bin")
    assert rundirname(s, f) == "Epoch3_g0"
    f = os.path.join(s, "Epoch3_g0", "x.nidq.meta")
    assert rundirname(s, f) == "Epoch3_g0"


def test_daq_system_configuration():
    c = lab_device("vhlab", "vhneuropixelsGLX_spike2")
    assert c["FileNavigatorClass"] == "ndi.setup.file.navigator.vhlab_np_imecdir"
    assert c["DaqReaderClass"] == "ndi.daq.reader.mfdaq.ndr"
    assert c["DaqReaderFileParameters"] == "neuropixelsGLX"
    assert c["FileParameters"] == PATTERNS


def test_vhlab_session_finds_vision_run_once(session_dir):
    # With all vhlab DAQ systems added, the vision-rig run is found by
    # vhneuropixelsGLX_spike2 and not by vhneuropixelsGLX.
    make_vision_run(session_dir, "Epoch1_g0")
    S = ndi_session_dir("npexp", str(session_dir))
    ndi.setup.vhlab(S)

    d = S.daqsystem_load(name="^vhneuropixelsGLX_spike2$")
    assert d
    if isinstance(d, list):
        d = d[0]
    assert isinstance(d.filenavigator, ndi_setup_file_navigator_vhlab_np_imecdir)
    assert len(d.filenavigator.selectfilegroups_disk()) == 1

    g = S.daqsystem_load(name="^vhneuropixelsGLX$")
    assert g
    if isinstance(g, list):
        g = g[0]
    assert g.filenavigator.selectfilegroups_disk() == []
