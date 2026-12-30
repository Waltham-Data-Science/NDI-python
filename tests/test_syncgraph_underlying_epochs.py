"""Time conversion between probes and elements, through the DAQ systems.

MATLAB counterpart: ``ndi.time.syncgraph/addunderlyingepochs`` and
``ndi.epoch.epochset/underlyingepochnodes``. NDI-matlab has no test of these
with known answers, so the answers here are worked out by hand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ndi.daq.reader.mfdaq import ndi_daq_reader_mfdaq_intan
from ndi.daq.system_mfdaq import ndi_daq_system_mfdaq
from ndi.document import ndi_document
from ndi.element_timeseries import ndi_element_timeseries
from ndi.epoch.epochset import epochnodes_of, ndi_epoch_epochset
from ndi.file.navigator.epochdir import ndi_file_navigator_epochdir
from ndi.neuron import ndi_neuron
from ndi.session import ndi_session_dir
from ndi.subject import ndi_subject
from ndi.time import ndi_time_clocktype, ndi_time_timereference
from ndi.time.syncgraph import ndi_time_syncgraph
from ndi.time.syncrule_base import ndi_time_syncrule
from ndi.time.timemapping import ndi_time_timemapping

LOCAL = ndi_time_clocktype.DEV_LOCAL_TIME
UTC = ndi_time_clocktype.UTC
EXP = ndi_time_clocktype.EXP_GLOBAL_TIME


# epoch -> DAQ system -> its clocks and the times of the epoch on each
TIMES = {
    "rec1": {"vis": {LOCAL: (0, 100)}, "ephys": {LOCAL: (0, 210)}},
    "rec2": {"vis": {LOCAL: (0, 50)}, "ephys": {LOCAL: (0, 110)}},
}


class _rule(ndi_time_syncrule):
    """In rec1 ephys = 2*vis + 3; in rec2 ephys = 2*vis + 5."""

    def __init__(self):
        super().__init__({})
        self.calls = 0

    def apply(self, epochnode_a, epochnode_b, daqsystem1=None):
        self.calls += 1
        assert daqsystem1.name == epochnode_a["objectname"]
        assert epochnode_a["epoch_clock"].type  # a clock, not text
        if not epochnode_a["epoch_clock"] == epochnode_b["epoch_clock"] == LOCAL:
            return None, None
        folders = [
            Path(n["underlying_epochs"]["underlying"][0]).parent.name
            for n in (epochnode_a, epochnode_b)
        ]
        if folders[0] != folders[1]:
            return None, None
        to_ephys = ndi_time_timemapping([2.0, {"rec1": 3.0, "rec2": 5.0}[folders[0]]])
        return 1.0, to_ephys if epochnode_b["objectname"] == "ephys" else to_ephys.inverse()


@pytest.fixture
def times():
    """The times of the recordings, which a test may change before it uses them."""
    return {e: {d: dict(c) for d, c in v.items()} for e, v in TIMES.items()}


@pytest.fixture
def session(tmp_path, monkeypatch, times):
    """A stimulator on the DAQ system 'vis' and an electrode on 'ephys', two epochs."""

    def clocks(epochfiles):
        file = next(Path(f) for f in epochfiles if f.endswith(".rhd"))
        return times[file.parent.name][file.stem]

    reader = ndi_daq_reader_mfdaq_intan
    monkeypatch.setattr(reader, "epochclock", lambda self, files: list(clocks(files)))
    monkeypatch.setattr(reader, "t0_t1", lambda self, files: list(clocks(files).values()))

    s = ndi_session_dir("exp1", str(tmp_path))
    s.database_add(ndi_subject("mouse@nosuchlab.org", "").newdocument())
    probes = {"vis": ("screen", "stimulator", "md1"), "ephys": ("ctx", "n-trode", "ai1-4")}
    for daq, (name, kind, channels) in probes.items():
        for epoch in TIMES:
            (tmp_path / epoch).mkdir(exist_ok=True)
            (tmp_path / epoch / f"{daq}.rhd").write_text("x")
            (tmp_path / epoch / f"{daq}.txt").write_text(
                "name\treference\ttype\tdevicestring\tsubjectstring\n"
                f"{name}\t1\t{kind}\t{daq}:{channels}\tmouse@nosuchlab.org\n"
            )
            (tmp_path / epoch / "shared.txt").write_text("x")
        nav = ndi_file_navigator_epochdir(
            s,
            [f"{daq}.rhd", f"{daq}.txt", "shared.txt"],
            "ndi.epoch.epochprobemap_daqsystem",
            [f"{daq}.txt"],
        )
        s.daqsystem_add(ndi_daq_system_mfdaq(daq, nav, reader()))
    return s


@pytest.fixture
def rule(session):
    r = _rule()
    session.syncgraph.add_rule(r)
    return r


def _probe(session, kind):
    return next(p for p in session.getprobes() if p.type == kind)


def _epochids(obj):
    """The epoch ids of an object by recording; each DAQ system has its own ids."""
    epoch_ids = {}
    while not hasattr(obj, "getprobes"):  # down to the DAQ system
        obj = obj.epochtable()[0][0]["underlying_epochs"]["underlying"]
    for entry in obj.epochtable():
        folder = Path(entry["underlying_epochs"]["underlying"][0]).parent.name
        epoch_ids[folder] = entry["epoch_id"]
    return epoch_ids


def _neuron(session, probe, spikes=None):
    """A neuron of a probe, with some spikes in every epoch, as read from the database."""
    neuron = ndi_neuron(session, "unit", 1, probe, direct=False, subject_id=probe.subject_id)
    if not session.database_search(probe.searchquery()):
        session.database_add(probe.newdocument())
    session.database_add(neuron.newdocument())
    for entry in probe.epochtable()[0]:
        t = np.array([10.0, 20.0])
        neuron.addepoch(entry["epoch_id"], [LOCAL], [entry["t0_t1"][0]], t, np.ones(2))
    (doc,) = session.database_search(neuron.searchquery())
    return session._document_to_object(doc)


def _convert(session, obj, clock, epoch, t, out, clock_out, time=0):
    ref = ndi_time_timereference(obj, clock, epoch, time)
    return session.syncgraph.time_convert(ref, t, out, clock_out)


def test_probe_to_probe(session, rule):
    screen, ctx = _probe(session, "stimulator"), _probe(session, "n-trode")
    vis, ephys = _epochids(screen), _epochids(ctx)
    for recording, shift in (("rec1", 3), ("rec2", 5)):
        t, ref, msg = _convert(session, screen, LOCAL, vis[recording], 10.0, ctx, LOCAL)
        assert (t, ref.epoch, ref.time, msg) == (20 + shift, ephys[recording], 0, "")
        assert ref.referent is ctx and ref.clocktype == LOCAL
        t, ref, _ = _convert(session, ctx, LOCAL, ephys[recording], 20.0 + shift, screen, LOCAL)
        assert (t, ref.epoch) == (10, vis[recording])
    # the time of the reference is subtracted, as in MATLAB
    t, *_ = _convert(session, screen, LOCAL, vis["rec1"], 10.0, ctx, LOCAL, time=4)
    assert t == 2 * (10 - 4) + 3
    # an array of times, and an epoch number
    t, *_ = _convert(session, screen, LOCAL, vis["rec1"], np.array([0.0, 1.0]), ctx, LOCAL)
    np.testing.assert_allclose(t, [3, 5])
    number = [e["epoch_id"] for e in screen.epochtable()[0]].index(vis["rec2"]) + 1
    assert _convert(session, screen, LOCAL, number, 10.0, ctx, LOCAL)[0] == 25


def test_stimulator_to_neuron(session, rule):
    """What the tuning response and reverse correlation calculators need."""
    screen, ctx = _probe(session, "stimulator"), _probe(session, "n-trode")
    vis, ephys = _epochids(screen), _epochids(ctx)
    neuron = _neuron(session, ctx)
    assert type(neuron.underlying_element) is type(ctx)
    t, ref, msg = _convert(session, screen, LOCAL, vis["rec2"], 10.0, neuron, LOCAL)
    assert (t, ref.epoch, msg) == (25, ephys["rec2"], "")
    _, times, _ = neuron.readtimeseries(ref.epoch, 0, 100)
    back, ref, _ = _convert(session, neuron, LOCAL, ref.epoch, np.ravel(times), screen, LOCAL)
    np.testing.assert_allclose(back, [2.5, 7.5])
    assert ref.epoch == vis["rec2"]
    # a second object of the same neuron adds nothing to the graph
    n = len(session.syncgraph.graphinfo().nodes)
    (doc,) = session.database_search(neuron.searchquery())
    again = session._document_to_object(doc)
    assert _convert(session, screen, LOCAL, vis["rec1"], 0.0, again, LOCAL)[0] == 3
    assert len(session.syncgraph.graphinfo().nodes) == n == 4 + 2 + 2 + 2


def test_no_way_between_them(session):
    screen, ctx = _probe(session, "stimulator"), _probe(session, "n-trode")
    vis = _epochids(screen)
    t, ref, msg = _convert(session, screen, LOCAL, vis["rec1"], 1.0, ctx, LOCAL)
    assert t is None and ref is None and "no path" in msg
    assert "source" in _convert(session, screen, LOCAL, "nothing", 1.0, ctx, LOCAL)[2]
    assert "destination" in _convert(session, screen, LOCAL, vis["rec1"], 1.0, ctx, UTC)[2]


def test_through_a_global_clock(session, times):
    """The clocks of a DAQ system are those of its reader.

    Without rules, DAQ systems that both keep the experiment's time are connected.
    """
    for i, epoch in enumerate(("rec1", "rec2")):
        start = 1000 * (i + 1)
        times[epoch]["vis"][EXP] = (start, start + times[epoch]["vis"][LOCAL][1])
        times[epoch]["ephys"][EXP] = (start - 7, start - 7 + times[epoch]["ephys"][LOCAL][1])
    screen, ctx = _probe(session, "stimulator"), _probe(session, "n-trode")
    vis, ephys = _epochids(screen), _epochids(ctx)
    t, ref, msg = _convert(session, screen, EXP, vis["rec2"], 2010.0, ctx, EXP)
    assert msg == ""
    assert (t, ref.epoch) == (2010, ephys["rec2"])
    # the epoch that was running at the time, when no epoch is given
    t, ref, _ = _convert(session, screen, EXP, None, 1010.0, ctx, EXP)
    assert (t, ref.epoch) == (1010, ephys["rec1"])
    assert _convert(session, screen, EXP, None, 500.0, ctx, EXP)[2] == "ERROR:noParentEpoch"
    # to a local clock every epoch of ctx is as near as any other
    assert "Too many paths" in _convert(session, screen, LOCAL, vis["rec2"], 1.0, ctx, LOCAL)[2]


def test_saved_mappings(session, rule):
    """A DAQ system with stored mappings uses those, not its files."""
    screen, ctx = _probe(session, "stimulator"), _probe(session, "n-trode")
    vis, ephys = _epochids(screen), _epochids(ctx)
    for d in reversed(session.syncgraph.new_document()):  # the graph depends on the rules
        session.database_add(d)
    for cost, mapping in ((3.0, [1, 50]), (2.0, [1, 40])):
        nodes = {}
        for x, name, ids in (("a", "vis", vis), ("b", "ephys", ephys)):
            nodes[f"epochnode_{x}"] = {
                "epoch_id": ids["rec1"],
                "epoch_session_id": session.id(),
                "epochprobemap": "",
                "epoch_clock": "dev_local_time",
                "t0_t1": [0, 100],
                "objectname": name,
                "objectclass": "ndi.daq.system.mfdaq",
            }
        doc = ndi_document(
            "syncrule_mapping", syncrule_mapping={"cost": cost, "mapping": mapping, **nodes}
        )
        doc.set_session_id(session.id())
        doc.set_dependency_value("syncgraph_id", session.syncgraph.id)
        doc.set_dependency_value("syncrule_id", rule.id)
        session.database_add(doc)
    assert len(session.syncgraph.get_ingested()) == 2
    t, ref, _ = _convert(session, screen, LOCAL, vis["rec1"], 10.0, ctx, LOCAL)
    assert (t, ref.epoch) == (50, ephys["rec1"])  # that with the lowest cost
    assert "no path" in _convert(session, screen, LOCAL, vis["rec2"], 1.0, ctx, LOCAL)[2]
    assert rule.calls == 0


def test_elements_without_a_daq_system(tmp_path):
    """Elements with a utc clock, as ndi.mock makes them in MATLAB."""
    s = ndi_session_dir("mock", str(tmp_path))
    subject = ndi_subject("mock@nosuchlab.org", "").newdocument()
    s.database_add(subject)
    elements = []
    for name, start in (("stim", 1000.0), ("cell", 998.0)):
        e = ndi_element_timeseries(
            session=s, name=name, reference=1, type="t", direct=False, subject_id=subject.id
        )
        s.database_add(e.newdocument())
        _, doc = e.addepoch("e1", [LOCAL], [(0.0, 60.0)], add_to_database=False)
        # two clocks in one epoch, in the form that MATLAB stores
        doc.document_properties["element_epoch"] = {
            "epoch_clock": "dev_local_time,utc",
            "t0_t1": [[0.0, start], [60.0, start + 60]],
        }
        s.database_add(doc)
        e.resetepochtable()
        elements.append(e)
    stim, cell = elements
    (entry,) = stim.epochtable()[0]
    assert entry["epoch_clock"] == [LOCAL, UTC]
    assert entry["t0_t1"] == [(0, 60), (1000, 1060)]
    t, ref, _ = _convert(s, stim, LOCAL, "e1", 10.0, cell, LOCAL)
    assert (t, ref.epoch) == (12, "e1")
    assert _convert(s, cell, UTC, None, 1010.0, stim, LOCAL)[0] == 10


def test_epochs_of_an_element_follow_those_underneath(session):
    ctx = _probe(session, "n-trode")
    neuron = _neuron(session, ctx)
    ids = [e["epoch_id"] for e in ctx.epochtable()[0]]
    # an epoch that the probe does not have is not returned, as in MATLAB
    neuron.addepoch("another", [LOCAL], [(0.0, 1.0)])
    et, _ = neuron.epochtable()
    assert [e["epoch_id"] for e in et] == ids and [e["epoch_number"] for e in et] == [1, 2]
    assert [e["underlying_epochs"]["epoch_id"] for e in et] == ids

    nodes, cost, mapping = neuron.underlyingepochnodes(epochnodes_of(neuron)[0])
    assert [n["objectname"] for n in nodes] == ["neuron: unit | 1", "probe: ctx | 1", "ephys"]
    inf = np.inf
    np.testing.assert_array_equal(cost, [[1, 1, inf], [1, 2, 2], [inf, 2, 2]])
    assert mapping[0][2] is None and mapping[1][2] == ndi_time_timemapping([1, 0])


def test_only_epochsets():
    with pytest.raises(TypeError, match="epochset"):
        ndi_time_syncgraph().addunderlyingepochs("ctx")


def test_utc_epoch_also_has_a_local_clock():
    class one(ndi_epoch_epochset):
        def buildepochtable(self):
            return [
                {
                    "epoch_number": 1,
                    "epoch_id": "e1",
                    "epoch_session_id": "",
                    "epoch_clock": [UTC],
                    "t0_t1": [(500.0, 510.0)],
                }
            ]

        def epochsetname(self):
            return "one"

        def issyncgraphroot(self):
            return True

    nodes, cost, mapping = one().underlyingepochnodes(epochnodes_of(one())[0])
    assert [n["epoch_clock"] for n in nodes] == [UTC, LOCAL]
    assert nodes[1]["t0_t1"] == (0, 10)
    assert mapping[0][1].map(503) == 3 and mapping[1][0].map(3) == 503
    np.testing.assert_array_equal(cost, np.ones((2, 2)))
