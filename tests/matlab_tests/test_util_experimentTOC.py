"""
Port of MATLAB ndi.unittest.util.TestExperimentTOC.

MATLAB source file:
  tests/+ndi/+unittest/+util/TestExperimentTOC.m

Each test builds a small directory tree in a temporary folder with files of
known sizes and checks the lines that experimentTOC returns.
"""

import os

import pytest

from ndi.util import experimentTOC


def writeBytes(fileName, nBytes):
    """Create FILENAME containing NBYTES zero bytes."""
    os.makedirs(os.path.dirname(fileName), exist_ok=True)
    with open(fileName, "wb") as f:
        f.write(bytes(nBytes))


@pytest.fixture
def rootDir(tmp_path):
    d = tmp_path / "root"
    d.mkdir()
    return str(d)


class TestExperimentTOC:
    """Port of ndi.unittest.util.TestExperimentTOC."""

    def test_lists_files_with_sizes_and_nested_directories(self, rootDir):
        writeBytes(os.path.join(rootDir, "a.txt"), 10)
        writeBytes(os.path.join(rootDir, "sub", "b.bin"), 2048)
        writeBytes(os.path.join(rootDir, "sub", "deeper", "c.meta"), 3 * 1024**2)

        lines = experimentTOC(rootDir)

        expected = [
            rootDir + os.sep,
            "    a.txt  (10 B)",
            "    sub/",
            "        b.bin  (2.0 KB)",
            "        deeper/",
            "            c.meta  (3.0 MB)",
        ]
        assert lines == expected

    def test_empty_directory_lists_only_the_root(self, rootDir):
        assert experimentTOC(rootDir) == [rootDir + os.sep]

    def test_hidden_entries_are_skipped(self, rootDir):
        writeBytes(os.path.join(rootDir, "visible.txt"), 1)
        writeBytes(os.path.join(rootDir, ".hiddenfile"), 1)
        writeBytes(os.path.join(rootDir, ".ndi", "database.sqlite"), 1)

        lines = experimentTOC(rootDir)

        assert len(lines) == 2
        assert any("visible.txt" in ln for ln in lines)
        assert not any(".hiddenfile" in ln for ln in lines)
        assert not any(".ndi" in ln for ln in lines)
        assert not any("database.sqlite" in ln for ln in lines)

    def test_long_directories_are_summarized(self, rootDir):
        for i in range(1, 6):
            writeBytes(os.path.join(rootDir, f"f{i}.dat"), 100)

        lines = experimentTOC(rootDir, maxFilesPerDir=2)

        expected = [
            rootDir + os.sep,
            "    f1.dat  (100 B)",
            "    f2.dat  (100 B)",
            "    ... 3 more files (300 B total)",
        ]
        assert lines == expected

    def test_out_file_matches_returned_lines(self, rootDir, tmp_path):
        writeBytes(os.path.join(rootDir, "a.txt"), 10)
        outFile = tmp_path / "toc.txt"

        lines = experimentTOC(rootDir, outFile=outFile)

        assert outFile.is_file()
        assert outFile.read_text(encoding="utf-8") == "\n".join(lines) + "\n"

    def test_prints_when_asked(self, rootDir, capsys):
        """MATLAB: testPrintsWhenNoOutputRequested (Python has no nargout)."""
        writeBytes(os.path.join(rootDir, "a.txt"), 10)
        experimentTOC(rootDir, printOutput=True)
        assert "a.txt  (10 B)" in capsys.readouterr().out

    def test_nonexistent_directory_errors(self, rootDir):
        missing = os.path.join(rootDir, "doesNotExist")
        with pytest.raises(NotADirectoryError):
            experimentTOC(missing)

    def test_max_files_per_dir_must_be_positive(self, rootDir):
        """MATLAB: mustBePositive, mustBeInteger on maxFilesPerDir."""
        with pytest.raises(ValueError):
            experimentTOC(rootDir, maxFilesPerDir=0)
