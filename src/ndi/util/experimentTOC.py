"""ndi.util.experimentTOC - table of contents of the files in an experiment directory.

MATLAB counterpart: ``src/ndi/+ndi/+util/experimentTOC.m``
"""

from __future__ import annotations

import os
from pathlib import Path

import pydantic
from pydantic import PositiveInt

__all__ = ["experimentTOC"]


@pydantic.validate_call
def experimentTOC(
    rootDir: str | Path,
    outFile: str | Path = "",
    maxFilesPerDir: PositiveInt = 25,
    printOutput: bool = False,
) -> list[str]:
    """Return (and optionally print or save) a table of contents of ROOTDIR.

    MATLAB equivalent: ``ndi.util.experimentTOC``

    Walks ``rootDir`` recursively and lists each file with its size,
    indenting the contents of each subdirectory. Hidden entries (names
    beginning with ``'.'``, such as the ``.ndi`` database directory) are
    skipped. A directory with more than ``maxFilesPerDir`` files lists the
    first ``maxFilesPerDir`` and summarizes the remainder (count and total
    size). Entries are listed in name order, files before subdirectories.

    Args:
        rootDir: The experiment directory to describe. Must exist.
        outFile: Text file to write the table of contents to (default
            ``''``: do not write a file). The file holds the lines joined by
            newlines, with a trailing newline.
        maxFilesPerDir: Maximum number of files listed per directory.
        printOutput: Also print the table of contents. MATLAB prints when
            no output is requested (``nargout == 0``); Python has no
            ``nargout``, so printing is asked for explicitly.

    Returns:
        The table of contents, one string per line. The first line is
        ``rootDir`` followed by the path separator.

    Raises:
        NotADirectoryError: if ``rootDir`` is not an existing directory
            (MATLAB: ``mustBeFolder``).

    Example:
        >>> experimentTOC('/data/myExperiment', outFile='experiment_toc.txt')
    """
    rootDir = os.fspath(rootDir)
    if not os.path.isdir(rootDir):
        raise NotADirectoryError(f"ndi.util.experimentTOC: {rootDir} is not a folder.")

    lines = [rootDir + os.sep]
    _walkDir(rootDir, "    ", maxFilesPerDir, lines)
    txt = "\n".join(lines)

    outFile = os.fspath(outFile)
    if outFile:
        try:
            with open(outFile, "w", encoding="utf-8", newline="\n") as fid:
                fid.write(txt + "\n")
        except OSError as e:
            raise OSError(f"Could not open {outFile} for writing.") from e

    if printOutput:
        print(txt)

    return lines


def _walkDir(dirName: str, indent: str, maxFiles: int, lines: list[str]) -> None:
    """Append the files and subdirectories of DIRNAME to LINES."""
    try:
        names = sorted(os.listdir(dirName))
    except OSError:
        return
    names = [n for n in names if not n.startswith(".")]

    files = []
    subDirs = []
    for n in names:
        full = os.path.join(dirName, n)
        if os.path.isdir(full):
            subDirs.append(n)
        else:
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            files.append((n, size))

    for name, size in files[:maxFiles]:
        lines.append(f"{indent}{name}  ({_humanSize(size)})")
    if len(files) > maxFiles:
        rest = files[maxFiles:]
        lines.append(
            f"{indent}... {len(rest)} more files ({_humanSize(sum(s for _, s in rest))} total)"
        )

    for name in subDirs:
        lines.append(f"{indent}{name}/")
        _walkDir(os.path.join(dirName, name), indent + "    ", maxFiles, lines)


def _humanSize(nbytes: int) -> str:
    """Format a byte count as a human-readable string."""
    units = ["B", "KB", "MB", "GB", "TB"]
    b = float(nbytes)
    k = 0
    while b >= 1024 and k < len(units) - 1:
        b = b / 1024
        k += 1
    if k == 0:
        return f"{int(b)} {units[k]}"
    return f"{b:.1f} {units[k]}"
