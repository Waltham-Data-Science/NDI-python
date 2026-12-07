"""
Port of MATLAB ndi.unittest.probe.EpochProbeMapSubjectMatchTest.

MATLAB source file:
  tests/+ndi/+unittest/+probe/EpochProbeMapSubjectMatchTest.m

ndi.probe/epochprobemapmatch must check the subject. Two probes with the
same name, reference, and type but different subjects are different probes
(see ndi.session/getprobes). Each must match only the epochprobemap records
that name its own subject, whether the record gives the subject's local
identifier or its document ID. See VH-Lab/NDI-matlab issue 1012.

Python note: MATLAB's ndi.element constructor resolves a subject local
identifier ('wildtype1@test') to the subject document ID. The Python
constructor takes the document ID itself, so the fixture resolves it with
ndi_subject.does_subjectstring_match_session_document first.
"""

import pytest

from ndi.epoch import ndi_epoch_epochprobemap__daqsystem as epm_daqsystem
from ndi.probe import ndi_probe
from ndi.probe.timeseries_mfdaq import ndi_probe_timeseries_mfdaq
from ndi.session.dir import ndi_session_dir
from ndi.subject import ndi_subject


@pytest.fixture
def subject_setup(tmp_path):
    """Session with two subjects and two same-named probes, one per subject."""
    session = ndi_session_dir("test_session", tmp_path)

    docA = ndi_subject("wildtype1@test", "subject A").newdocument()
    docB = ndi_subject("otrcre1@test", "subject B").newdocument()
    session.database_add([docA, docB])

    _, sidA = ndi_subject.does_subjectstring_match_session_document(session, "wildtype1@test")
    _, sidB = ndi_subject.does_subjectstring_match_session_document(session, "otrcre1@test")

    probeA = ndi_probe_timeseries_mfdaq(
        session=session, name="cell1", reference=1, type="patch-Vm", subject_id=sidA
    )
    probeB = ndi_probe_timeseries_mfdaq(
        session=session, name="cell1", reference=1, type="patch-Vm", subject_id=sidB
    )
    return {
        "session": session,
        "SubjectIdA": docA.id,
        "SubjectIdB": docB.id,
        "ProbeA": probeA,
        "ProbeB": probeB,
    }


def _epm(name, reference, ptype, subject):
    return epm_daqsystem(
        name=name, reference=reference, type=ptype, devicestring="dev:ai1", subjectstring=subject
    )


class TestEpochProbeMapSubjectMatch:
    """Port of ndi.unittest.probe.EpochProbeMapSubjectMatchTest."""

    def test_probes_have_different_subjects(self, subject_setup):
        s = subject_setup
        assert s["ProbeA"].subject_id == s["SubjectIdA"]
        assert s["ProbeB"].subject_id == s["SubjectIdB"]

    def test_match_by_local_identifier(self, subject_setup):
        s = subject_setup
        epm = [
            _epm("cell1", 1, "patch-Vm", "wildtype1@test"),
            _epm("cell1", 1, "patch-Vm", "otrcre1@test"),
        ]
        assert s["ProbeA"].epochprobemapmatch(epm) == [True, False]
        assert s["ProbeB"].epochprobemapmatch(epm) == [False, True]

    def test_match_by_subject_document_id(self, subject_setup):
        s = subject_setup
        epm = [
            _epm("cell1", 1, "patch-Vm", s["SubjectIdA"]),
            _epm("cell1", 1, "patch-Vm", s["SubjectIdB"]),
        ]
        assert s["ProbeA"].epochprobemapmatch(epm) == [True, False]
        assert s["ProbeB"].epochprobemapmatch(epm) == [False, True]

    def test_name_reference_type_still_checked(self, subject_setup):
        s = subject_setup
        epm = [
            _epm("cell2", 1, "patch-Vm", "wildtype1@test"),
            _epm("cell1", 2, "patch-Vm", "wildtype1@test"),
            _epm("cell1", 1, "patch-I", "wildtype1@test"),
            _epm("cell1", 1, "PATCH-VM", "wildtype1@test"),
        ]
        assert s["ProbeA"].epochprobemapmatch(epm) == [False, False, False, True]

    def test_precomputed_subject_strings(self, subject_setup):
        s = subject_setup
        strings = s["ProbeA"].subjectmatchstrings()
        assert s["SubjectIdA"] in strings
        assert "wildtype1@test" in strings
        epm = _epm("cell1", 1, "patch-Vm", "otrcre1@test")
        assert s["ProbeA"].epochprobemapmatch(epm, strings) is False

    def test_subjectstringmatch_empty_means_no_check(self):
        epm = _epm("cell1", 1, "patch-Vm", "otrcre1@test")
        assert ndi_probe.subjectstringmatch(epm, []) == [True]
        assert ndi_probe.subjectstringmatch(epm, ["wildtype1@test"]) == [False]

    def test_empty_record_subject_still_matches(self, subject_setup):
        """A record that names no subject keeps the old name/reference/type behaviour."""
        s = subject_setup
        epm = _epm("cell1", 1, "patch-Vm", "")
        assert s["ProbeA"].epochprobemapmatch(epm) is True
        assert s["ProbeB"].epochprobemapmatch(epm) is True

    def test_cache_keys_differ_by_subject(self, subject_setup):
        s = subject_setup
        _, keyA = s["ProbeA"].getcache()
        _, keyB = s["ProbeB"].getcache()
        assert keyA
        assert keyA != keyB, "Probes with different subjects must not share a cached epoch table."

    # --- Python-side extras (not in the MATLAB test) ---

    def test_unknown_subject_is_not_checked(self, subject_setup):
        """A probe whose subject document is not in the session keeps the old match."""
        s = subject_setup
        probe = ndi_probe(
            session=s["session"], name="cell1", reference=1, type="patch-Vm", subject_id="nope"
        )
        assert probe.subjectmatchstrings() == []
        epm = _epm("cell1", 1, "patch-Vm", "otrcre1@test")
        assert probe.epochprobemapmatch(epm) is True

    def test_find_matching_epochprobemap_respects_subject(self, subject_setup):
        """buildepochtable / buildmultipleepochtables pick each probe's own record."""
        s = subject_setup
        epms = [
            _epm("cell1", 1, "patch-Vm", "otrcre1@test"),
            _epm("cell1", 1, "patch-Vm", "wildtype1@test"),
        ]
        assert s["ProbeA"]._find_matching_epochprobemap(epms).subjectstring == "wildtype1@test"
        assert s["ProbeB"]._find_matching_epochprobemap(epms).subjectstring == "otrcre1@test"
