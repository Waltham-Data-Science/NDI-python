"""How ndi.file.navigator groups files into epochs.

The rules are those of MATLAB's findfilegroups (vhlab-toolbox-matlab). The
first class ports +vlt/+unittest/+file/findfilegroupsTest.m, except
test_search_depth: the Python function has no SearchDepth option.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import ndi.setup
from ndi.file.navigator import find_file_groups, ndi_file_navigator
from ndi.query import ndi_query
from ndi.session.dir import ndi_session_dir
from ndi.subject import ndi_subject


def make_files(directory: Path, *names: str) -> None:
    for name in names:
        f = directory / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")


def groups(directory: Path, *patterns: str) -> list[list[str]]:
    """The file groups, as paths relative to DIRECTORY."""
    return [
        [Path(f).relative_to(directory).as_posix() for f in group]
        for group in find_file_groups(str(directory), patterns)
    ]


class TestMatlabFindfilegroups:
    def test_wildcard_search(self, tmp_path):
        make_files(tmp_path, "a.ext", "b.ext", "sub/c.ext")
        assert groups(tmp_path, r".*\.ext$") == [["a.ext"], ["b.ext"], ["sub/c.ext"]]

    def test_cooccurring_files(self, tmp_path):
        make_files(tmp_path, "myfile.ext1", "myfile.ext2", "sub/another.ext1")
        assert groups(tmp_path, "myfile.ext1", "myfile.ext2") == [["myfile.ext1", "myfile.ext2"]]

    def test_common_substring(self, tmp_path):
        make_files(tmp_path, "myfile_A.ext1", "myfile_A.ext2", "myfile_B.ext1")
        make_files(tmp_path, "sub/myfile_C.ext1", "sub/myfile_C.ext2")
        assert groups(tmp_path, r"myfile_#\.ext1", r"myfile_#\.ext2") == [
            ["myfile_A.ext1", "myfile_A.ext2"],
            ["sub/myfile_C.ext1", "sub/myfile_C.ext2"],
        ]


class TestGroupingRules:
    def test_every_pattern_must_match(self, tmp_path):
        """The vhneuropixels patterns do not claim every reference.txt."""
        make_files(tmp_path, "t1/reference.txt", "t1/spike2data.smr")
        make_files(tmp_path, "t2/reference.txt", "t2/r_g0_imec0.ap.bin", "t2/r_g0_imec0.ap.meta")
        patterns = ("reference.txt", "#_g0_imec0.ap.bin", "#_g0_imec0.ap.meta")
        assert groups(tmp_path, *patterns) == [
            ["t2/reference.txt", "t2/r_g0_imec0.ap.bin", "t2/r_g0_imec0.ap.meta"]
        ]

    def test_files_of_a_group_are_in_one_directory(self, tmp_path):
        make_files(tmp_path, "a.dat", "sub/a.txt")
        assert groups(tmp_path, "#.dat", "#.txt") == []

    def test_files_are_in_pattern_order(self, tmp_path):
        make_files(tmp_path, "a.dat", "a.txt")
        assert groups(tmp_path, "#.txt", "#.dat") == [["a.txt", "a.dat"]]

    def test_a_directory_comes_before_its_subdirectories(self, tmp_path):
        make_files(tmp_path, "b/x.dat", "a/c/x.dat", "a/x.dat", "z.dat")
        assert groups(tmp_path, "#.dat") == [["z.dat"], ["a/x.dat"], ["a/c/x.dat"], ["b/x.dat"]]

    def test_regular_expression_with_a_substitute(self, tmp_path):
        make_files(tmp_path, "r1.nidq.bin", "r1.nidq.meta", "r2.nidq.bin", "r2.nidq.metadata")
        assert groups(tmp_path, r"#\.nidq\.bin\>", r"#\.nidq\.meta\>") == [
            ["r1.nidq.bin", "r1.nidq.meta"]
        ]

    def test_substitute_with_regular_expression_characters(self, tmp_path):
        make_files(tmp_path, "r(1.dat", "r(1.txt")
        assert groups(tmp_path, "#.dat", "#.txt") == [["r(1.dat", "r(1.txt"]]

    def test_two_symbols_need_a_known_substitute(self, tmp_path):
        make_files(tmp_path, "a.dat", "a_a.txt", "a_b.txt")
        assert groups(tmp_path, "#.dat", "#_#.txt") == [["a.dat", "a_a.txt"]]
        with pytest.raises(ValueError, match="multiple locations"):
            groups(tmp_path, "#_#.txt")


PATTERNS = ["data_#.rhd", "data_log_#.txt"]


class TestEpochFiles:
    """Epochs that share a directory have their own ids and probe map files."""

    @staticmethod
    def navigator(directory, patterns=PATTERNS):
        return ndi_file_navigator(ndi_session_dir("exp", str(directory)), list(patterns))

    @staticmethod
    def hidden(nav, stem, suffix="epochid.ndi"):
        return f".{stem}.{nav.filematch_hashstring()}.{suffix}"

    def ids(self, directory, patterns=PATTERNS):
        """Epoch id by the name of the first epoch file."""
        nav = self.navigator(directory, patterns)
        return {
            os.path.basename(nav.getepochfiles_number(n)[0]): nav.epochid(n)
            for n in range(1, len(nav.epochtable()) + 1)
        }

    def test_ids_are_distinct_and_kept(self, tmp_path):
        make_files(tmp_path, "data_1.rhd", "data_log_1.txt", "data_2.rhd", "data_log_2.txt")
        ids = self.ids(tmp_path)
        assert set(ids) == {"data_1.rhd", "data_2.rhd"}
        assert len(set(ids.values())) == 2
        assert self.ids(tmp_path) == ids

    def test_names_follow_the_first_file_as_in_matlab(self, tmp_path):
        make_files(tmp_path, "data_1.rhd", "data_log_1.txt")
        nav = self.navigator(tmp_path)
        assert os.path.basename(nav.epochidfilename(1)) == self.hidden(nav, "data_1")
        assert os.path.basename(nav.defaultepochprobemapfilename(1)) == self.hidden(
            nav, "data_1", "epochprobemap.ndi"
        )

    @pytest.mark.parametrize(
        ("patterns", "files", "older_stem"),
        [
            (["#.bin"], ["rec.bin"], "rec.bin"),
            (PATTERNS, ["data_1.rhd", "data_log_1.txt"], "data_"),
        ],
    )
    def test_an_id_saved_under_the_older_name_is_kept(self, tmp_path, patterns, files, older_stem):
        make_files(tmp_path, *files)
        nav = self.navigator(tmp_path, patterns)
        (tmp_path / self.hidden(nav, older_stem)).write_text("epoch_saved")
        assert self.ids(tmp_path, patterns) == {files[0]: "epoch_saved"}

    def test_an_older_name_that_two_epochs_share_is_not_used(self, tmp_path):
        make_files(tmp_path, "data_1.rhd", "data_log_1.txt", "data_2.rhd", "data_log_2.txt")
        nav = self.navigator(tmp_path)
        (tmp_path / self.hidden(nav, "data_")).write_text("epoch_saved")
        ids = set(self.ids(tmp_path).values())
        assert len(ids) == 2
        assert "epoch_saved" not in ids

    def test_matlab_name_comes_first(self, tmp_path):
        make_files(tmp_path, "data_1.rhd", "data_log_1.txt")
        nav = self.navigator(tmp_path)
        (tmp_path / self.hidden(nav, "data_")).write_text("epoch_older")
        (tmp_path / self.hidden(nav, "data_1")).write_text("epoch_matlab")
        assert self.ids(tmp_path) == {"data_1.rhd": "epoch_matlab"}


def test_getprobes_of_a_vhlab_session(tmp_path, monkeypatch):
    """With every vhlab DAQ system, raw stimulus epochs give their probes.

    vhneuropixels used to claim the epoch for its reference.txt, and then
    failed because the epoch has no .meta file.
    """
    (tmp_path / "subject.txt").write_text("ferret_1@vhlab.org\n")
    make_files(
        tmp_path / "t00001",
        *("spike2data.smr", "stimtimes.txt", "verticalblanking.txt", "stims.mat"),
    )
    (tmp_path / "t00001" / "reference.txt").write_text("name\tref\ttype\nctx\t1\tsinglEC\n")
    session = ndi_session_dir("vhtest", str(tmp_path))
    ndi.setup.vhlab(session)

    # reading the recording's length needs the sonpipe program
    reader = session.daqsystem_load(name="^vhvis_spike2$").daqreader
    monkeypatch.setattr(type(reader), "t0_t1", lambda self, files: [(0.0, 1.0)])

    epochs = {daq.name: len(daq.epochtable()) for daq in session.daqsystem_load()}
    assert {name for name, n in epochs.items() if n} == {"vhvis_spike2"}
    (probe,) = session.getprobes()
    assert (probe.name, probe.reference, probe.type) == ("vhvis_spike2", 1, "stimulator")

    # the probe's subject was created from the epoch's subject string
    (subject,) = session.database_search(ndi_query("").isa("subject"))
    assert subject.document_properties["subject"]["local_identifier"] == "ferret_1@vhlab.org"
    assert probe.subject_id == subject.id
    assert [p.id for p in session.getprobes()] == [probe.id]


def test_a_subject_is_found_by_its_document_id(tmp_path):
    session = ndi_session_dir("exp", str(tmp_path))
    find = ndi_subject.does_subjectstring_match_session_document
    assert find(session, "mouse_1@lab.org") == (False, None)
    found, doc_id = find(session, "mouse_1@lab.org", True)
    assert found
    assert find(session, doc_id) == (True, doc_id)
    assert find(session, "not_a_subject", True) == (False, None)


if __name__ == "__main__":
    pytest.main([__file__])
