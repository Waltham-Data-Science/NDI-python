"""Tests for ndi.time.syncrule.randomPulses.

Port of NDI-matlab tests/+ndi/+unittest/+time/+syncrule/test_randomPulses.m
(with its MockMFDAQ and MockSession helpers). The rule matches a shared,
irregular pulse train recorded by two DAQ systems on independent clocks.
These tests use mock DAQ systems, so no data files are needed.

The pulse trains come from MT19937 seeded exactly as MATLAB's
``RandStream('mt19937ar', 'Seed', seed)``; ``numpy.random.RandomState``
produces the same doubles, so both suites run on the same data.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from ndi.common import ndi_common_PathConstants
from ndi.epoch.epochprobemap_daqsystem import ndi_epoch_epochprobemap__daqsystem
from ndi.setup.sync import syncrule_from_config_file
from ndi.time.syncrule.random_pulses import (
    RandomPulsesInvalidChannelError,
    RandomPulsesNoLogicalChannelError,
    ndi_time_syncrule_randomPulses,
)

# ---------------------------------------------------------------------------
# Mocks (MATLAB MockSession.m, MockMFDAQ.m)
# ---------------------------------------------------------------------------


class MockSession:
    def __init__(self):
        self.daqs: dict[str, MockMFDAQ] = {}

    def add_daq(self, daq):
        self.daqs[daq.name] = daq

    def daqsystem_load(self, name=None, **kwargs):
        # like the real session, 'name' is a regular expression
        return [d for n, d in self.daqs.items() if re.search(name, n)]

    def database_search(self, query):
        return []


class MockMFDAQ:
    """Records every readevents call in the class-level READ_LOG."""

    READ_LOG: list[dict] = []

    def __init__(self, name: str, session: MockSession):
        self.name = name
        self.session = session
        self.epochs: list[dict] = []
        self.events: dict[tuple[str, str, int], np.ndarray] = {}

    def add_epoch(self, epoch_id: str, files: list[str]):
        self.epochs.append(
            {
                "epoch_id": epoch_id,
                "underlying_epochs": {"underlying": files},
                "epoch_session_id": "sess1",
                "epoch_clock": [{"type": "dev_local_time"}],
                "t0_t1": [(0, 100)],
            }
        )
        return self

    def add_events(self, epoch_id: str, ch_type: str, ch: int, times):
        self.events[(epoch_id, ch_type, int(ch))] = np.asarray(times, dtype=float).ravel()
        return self

    def epochtable(self):
        return self.epochs

    def readevents(self, ch_type, ch, epoch, t0, t1):
        if isinstance(ch_type, (list, tuple)):
            ch_type = ch_type[0]
        ts = self.events.get((epoch, ch_type, int(ch)), np.zeros(0))
        ts = ts[(ts >= t0) & (ts <= t1)]  # honor the requested window
        MockMFDAQ.READ_LOG.append({"name": self.name, "epoch": epoch, "t0": t0, "t1": t1})
        return ts, np.ones_like(ts)


# ---------------------------------------------------------------------------
# Helpers (the MATLAB test's static methods)
# ---------------------------------------------------------------------------


def random_pulse_times(n: int, seed: int) -> np.ndarray:
    """N irregular pulse times (s) from a fixed seed."""
    s = np.random.RandomState(seed)
    return np.cumsum(0.2 + 0.8 * s.random_sample(n))


def make_node(daq_name: str, epoch_id: str, t0t1=(0, 1000)) -> dict:
    return {
        "objectname": daq_name,
        "epoch_id": epoch_id,
        "objectclass": "MockMFDAQ",
        "epoch_clock": {"type": "dev_local_time"},
        "t0_t1": list(t0t1),
        "underlying_epochs": {"underlying": [f"{epoch_id}_{daq_name}.dat"]},
    }


def long_recordings(seed: int, arduino_on_at: float):
    """Pulse trains for a short (daq1, 1800 s) and a long (daq2, 3000 s)
    recording of the same pulse generator.

    daq2 records the whole session; daq1 starts 500 s later on a clock that
    runs 50 ppm slow, so t2 = scale*t1 + shift. Pulses before ARDUINO_ON_AT
    (daq2 time) are missing on both. daq2 times have 0.1 ms of jitter.
    """
    M = random_pulse_times(6000, seed)
    M = M[(M > arduino_on_at) & (M < 3000)]
    scale = 1.00005
    shift = 500.0
    s = np.random.RandomState(seed + 100)
    T2 = M + 1e-4 * (s.random_sample(M.shape) - 0.5)
    T1 = (M[(M > shift) & (M < shift + 1800 * scale)] - shift) / scale
    return T1, T2, scale, shift


def make_params(ch1: str, ch2: str) -> dict:
    return {
        "daqsystem1_name": "daq1",
        "daqsystem2_name": "daq2",
        "daqsystem_ch1": ch1,
        "daqsystem_ch2": ch2,
        "epochclocktype": "dev_local_time",
        "errorOnFailure": False,
    }


def make_pair(T1, T2, type2="aep_t2", ch2=2):
    session = MockSession()
    daq1 = MockMFDAQ("daq1", session).add_epoch("e1", ["e1_daq1.dat"])
    daq2 = MockMFDAQ("daq2", session).add_epoch("e1", ["e1_daq2.dat"])
    daq1.add_events("e1", "dep", 1, T1)
    if T2 is not None:
        daq2.add_events("e1", type2, ch2, T2)
    session.add_daq(daq1)
    session.add_daq(daq2)
    return session, daq1, daq2


@pytest.fixture(autouse=True)
def _clear_cache():
    ndi_time_syncrule_randomPulses.clearEventCache()
    MockMFDAQ.READ_LOG.clear()
    yield
    ndi_time_syncrule_randomPulses.clearEventCache()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

parse = ndi_time_syncrule_randomPulses.parseChannel


def test_parse_digital_and_marker_channels():
    assert parse("dep1") == ("dep", 1)
    assert parse("mk12") == ("mk", 12)


def test_parse_analog_channel_with_threshold():
    assert parse("aep2_t1.5") == ("aep_t1.5", 2)
    assert parse("aen3_t-0.5") == ("aen_t-0.5", 3)
    assert parse("aimp4_t2") == ("aimp_t2", 4)


def test_parse_channel_without_number():
    # No channel number: the first logical channel (nan; resolved per epoch)
    t, n = parse("aep_t1.5")
    assert t == "aep_t1.5" and np.isnan(n)
    t, n = parse("dep")
    assert t == "dep" and np.isnan(n)


@pytest.mark.parametrize("bad", ["1", "_t1.5", "aep2_t", "aep2_tx", "aep_t", "dep1 ", "ai-2"])
def test_parse_rejects_bad_channels(bad):
    with pytest.raises(RandomPulsesInvalidChannelError):
        parse(bad)


def test_constructor_rejects_bad_channel():
    with pytest.raises(ValueError):
        ndi_time_syncrule_randomPulses(make_params("dep1", "aep2_tx"))


def test_vhlab_config_file_loads():
    config_file = (
        Path(ndi_common_PathConstants.COMMON_FOLDER)
        / "sync_rules"
        / "vhlab"
        / "vhneuropixelsGLX_nidq2vhspike2_sync.json"
    )
    rule = syncrule_from_config_file(config_file)
    assert isinstance(rule, ndi_time_syncrule_randomPulses)
    p = rule.parameters
    assert p["daqsystem1_name"] == "vhneuropixelsGLX_nidq"
    assert p["daqsystem2_name"] == "vhspike2_sync"
    assert p["daqsystem_ch1"] == "dep2"
    assert p["daqsystem_ch2"] == "aep_t1.5"
    assert not bool(p["errorOnFailure"])


def test_analog_pulses_with_late_start():
    # DAQ 2 reads the pulses from an analog channel ('aep2_t2') and only sees
    # the middle of DAQ 1's pulse train.
    T1 = random_pulse_times(300, 1)
    scale = 1.00002  # clock 2 runs slightly fast
    shift = 12.345  # clock 2 started 12.345 s later
    T2 = scale * T1[59:240] - shift  # MATLAB T1(60:240)
    _, daq1, daq2 = make_pair(T1, T2)

    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep2_t2"))
    node1 = make_node("daq1", "e1")
    node2 = make_node("daq2", "e1")

    # forward: daq1 -> daq2
    cost, mapping = rule.apply(node1, node2, daq1)
    assert cost == 1
    assert mapping.map(T1[99]) == pytest.approx(T2[99 - 59], abs=1e-4)
    assert mapping.map(T1[0]) == pytest.approx(scale * T1[0] - shift, abs=1e-4)

    # reverse: daq2 -> daq1
    cost, mapping = rule.apply(node2, node1, daq2)
    assert cost == 1
    assert mapping.map(T2[49]) == pytest.approx(T1[49 + 59], abs=1e-4)


def _epm(name, type_, devstr):
    return ndi_epoch_epochprobemap__daqsystem(
        name=name, reference=1, type=type_, devicestring=devstr, subjectstring="subject@lab.org"
    )


def test_first_logical_channel_from_probe_map():
    # 'aep_t2' (no channel number) reads the first channel that the epoch's
    # probe map assigns to DAQ 2; an entry for another DAQ that comes first
    # is ignored.
    T1 = random_pulse_times(250, 1)
    T2 = T1[39:200] - 7.5
    _, daq1, _ = make_pair(T1, T2, ch2=5)  # sync is on channel 5 today

    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep_t2"))
    node1 = make_node("daq1", "e1")
    node2 = make_node("daq2", "e1")
    node2["epochprobemap"] = [
        _epm("ctx", "stimulator", "otherdaq:ai3"),
        _epm("sync", "sync", "daq2:ai5"),
    ]

    cost, mapping = rule.apply(node1, node2, daq1)
    assert cost == 1
    assert mapping.map(T1[99]) == pytest.approx(T1[99] - 7.5, abs=1e-4)

    # On another day the cable is on channel 6: only the probe map changes.
    ndi_time_syncrule_randomPulses.clearEventCache()
    node2["epochprobemap"] = _epm("sync", "sync", "daq2:ai6")
    cost, _ = rule.apply(node1, node2, daq1)
    assert cost is None, "Channel 6 has no pulses in this mock, so no mapping."


def test_missing_probe_map_entry_gives_no_mapping():
    T1 = random_pulse_times(200, 1)
    _, daq1, _ = make_pair(T1, T1 - 3, ch2=5)
    node1 = make_node("daq1", "e1")
    node2 = make_node("daq2", "e1")
    node2["epochprobemap"] = _epm("ctx", "stimulator", "otherdaq:ai5")

    # errorOnFailure false: no mapping, no error
    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep_t2"))
    assert rule.apply(node1, node2, daq1) == (None, None)

    # errorOnFailure true: a clear error
    params = make_params("dep1", "aep_t2")
    params["errorOnFailure"] = True
    rule = ndi_time_syncrule_randomPulses(params)
    with pytest.raises(RandomPulsesNoLogicalChannelError):
        rule.apply(node1, node2, daq1)


def test_unrelated_pulse_trains_give_no_mapping():
    _, daq1, _ = make_pair(random_pulse_times(200, 1), random_pulse_times(200, 2))
    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep2_t2"))
    cost, mapping = rule.apply(make_node("daq1", "e1"), make_node("daq2", "e1"), daq1)
    assert cost is None and mapping is None


def test_no_pulses_give_no_mapping():
    # An epoch where the sync channel never changes yields no mapping rather
    # than an error.
    _, daq1, _ = make_pair(random_pulse_times(200, 1), None)
    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep2_t2"))
    cost, mapping = rule.apply(make_node("daq1", "e1"), make_node("daq2", "e1"), daq1)
    assert cost is None and mapping is None


def test_long_recordings_read_in_chunks():
    # A 30-minute recording (daq1) inside a 50-minute one (daq2), read in
    # 5-minute chunks: the mapping (including 50 ppm drift) is found from the
    # first and last chunks of daq1 without reading the rest of it.
    T1, T2, scale, shift = long_recordings(1, 0)
    _, daq1, daq2 = make_pair(T1, T2)
    params = make_params("dep1", "aep2_t2")
    params["chunkDuration"] = 300
    rule = ndi_time_syncrule_randomPulses(params)
    node1 = make_node("daq1", "e1", (0, 1800))
    node2 = make_node("daq2", "e1", (0, 3000))

    MockMFDAQ.READ_LOG.clear()
    cost, mapping = rule.apply(node1, node2, daq1)
    assert cost == 1
    # accurate at both ends of daq1 (drift is corrected)
    for t in (10, 900, 1790):
        assert mapping.map(t) == pytest.approx(scale * t + shift, abs=5e-4)

    seconds_read = sum(e["t1"] - e["t0"] for e in MockMFDAQ.READ_LOG if e["name"] == "daq1")
    assert (
        seconds_read <= 2 * 300 + 1
    ), "Only the first and last chunks of the shorter recording should be read."

    # the reverse direction reuses the cached result: no new reads
    MockMFDAQ.READ_LOG.clear()
    cost, mapping = rule.apply(node2, node1, daq2)
    assert cost == 1
    assert mapping.map(scale * 900 + shift) == pytest.approx(900, abs=5e-4)
    assert MockMFDAQ.READ_LOG == []


def test_late_start_across_chunks():
    # The pulse generator is switched on 1000 s into daq2 (500 s into daq1),
    # so daq1's first chunks have no pulses.
    T1, T2, scale, shift = long_recordings(2, 1000)
    _, daq1, _ = make_pair(T1, T2)
    params = make_params("dep1", "aep2_t2")
    params["chunkDuration"] = 300
    rule = ndi_time_syncrule_randomPulses(params)
    cost, mapping = rule.apply(
        make_node("daq1", "e1", (0, 1800)), make_node("daq2", "e1", (0, 3000)), daq1
    )
    assert cost == 1
    assert mapping.map(1700) == pytest.approx(scale * 1700 + shift, abs=5e-4)


def test_probe_starts_long_before_target():
    # daq1 (1800 s) starts 900 s before daq2 (2600 s) does, so daq1's first
    # chunks were recorded before daq2 started. The rule falls back to daq1's
    # last chunk, then fits the drift back to the start of the overlap.
    M = random_pulse_times(6000, 5)
    scale = 1.00005
    shift = -900 * scale  # t2 = scale*t1 + shift
    T1 = M[M < 1800]
    T2 = scale * M[(M > 900) & (M < 3500)] + shift
    _, daq1, _ = make_pair(T1, T2)
    params = make_params("dep1", "aep2_t2")
    params["chunkDuration"] = 300
    rule = ndi_time_syncrule_randomPulses(params)
    cost, mapping = rule.apply(
        make_node("daq1", "e1", (0, 1800)), make_node("daq2", "e1", (0, 2600 * scale)), daq1
    )
    assert cost == 1
    for t in (950, 1350, 1790):
        assert mapping.map(t) == pytest.approx(scale * t + shift, abs=5e-4)


def test_non_overlapping_long_recordings_give_no_mapping():
    # daq1 comes from a different part of the pulse train than daq2 ever saw:
    # every chunk of daq2 is scanned and no mapping results.
    _, T2, _, _ = long_recordings(3, 0)
    T1, _, _, _ = long_recordings(4, 0)
    _, daq1, _ = make_pair(T1, T2)
    params = make_params("dep1", "aep2_t2")
    params["chunkDuration"] = 300
    rule = ndi_time_syncrule_randomPulses(params)
    cost, mapping = rule.apply(
        make_node("daq1", "e1", (0, 1800)), make_node("daq2", "e1", (0, 3000)), daq1
    )
    assert cost is None and mapping is None


def test_invalid_chunk_duration():
    params = make_params("dep1", "aep2_t2")
    params["chunkDuration"] = 0
    with pytest.raises(ValueError):
        ndi_time_syncrule_randomPulses(params)


def test_pulse_times_are_cached():
    # A second apply on the same epochs reuses the cached pulse times;
    # clearEventCache forces them to be read again.
    T1 = random_pulse_times(200, 1)
    session, daq1, _ = make_pair(T1, T1 - 5)
    rule = ndi_time_syncrule_randomPulses(make_params("dep1", "aep2_t2"))
    node1 = make_node("daq1", "e1")
    node2 = make_node("daq2", "e1")
    _, mapping = rule.apply(node1, node2, daq1)
    assert mapping.map(T1[9]) == pytest.approx(T1[9] - 5, abs=1e-4)

    # Same DAQ name and epoch, but different events: the cache wins.
    daq1b = MockMFDAQ("daq1", session).add_epoch("e1", ["e1_daq1.dat"])
    daq1b.add_events("e1", "dep", 1, random_pulse_times(200, 3))
    cost, mapping = rule.apply(node1, node2, daq1b)
    assert cost == 1
    assert mapping.map(T1[9]) == pytest.approx(T1[9] - 5, abs=1e-4)

    # After clearing, the new (unrelated) events are read.
    ndi_time_syncrule_randomPulses.clearEventCache()
    cost, _ = rule.apply(node1, node2, daq1b)
    assert cost is None
