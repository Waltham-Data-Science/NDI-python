"""
ndi.setup.file.navigator.vhlab_np_imecdir - epochdir file navigator for
SpikeGLX runs whose probe files are in a ``*_imecN`` subdirectory.

This navigator is used by the vhlab ``vhneuropixelsGLX_spike2`` DAQ system
(the Neuropixels rig that is used with the Spike2-monitored visual stimulus
setup). Each SpikeGLX run is a first-level subdirectory of the session, and
SpikeGLX writes each probe's files into a subdirectory of that run
directory::

    mysession/
        Epoch1_g0/
            Epoch1_g0_t0.nidq.bin
            Epoch1_g0_t0.nidq.meta
            epochprobemap.txt
            Epoch1_g0_imec0/
                Epoch1_g0_t0.imec0.ap.bin
                Epoch1_g0_t0.imec0.ap.meta
        Epoch2_g0/
            ...

The stock ``ndi.file.navigator.epochdir`` only groups files that sit together
in one directory, so it cannot combine the probe files with the run's NI-DAQ
and epochprobemap files. This navigator forms one epoch per first-level run
directory from:

- the matching files directly in the run directory, and
- the matching files directly in its ``*_imecN`` subdirectories (directory
  names ending in ``'_imec'`` followed by digits).

An epoch is formed only if:

1. at least one matching file comes from a ``*_imecN`` subdirectory, and
2. every FileParameters pattern is matched by at least one file in the group
   (an AND, as in the stock epochdir navigator).

Rule 1 keeps this navigator from claiming runs recorded with the probe files
at the top of the run directory (the layout read by the ``vhneuropixelsGLX``
DAQ system with the stock epochdir navigator), so a session never reports the
same probe recording through both DAQ systems.

Deeper directories are not searched, and files whose names begin with ``.``
(including macOS ``._`` files) are skipped.

The epoch id is the name of the run directory (e.g., ``'Epoch1_g0'``).

FileParameters may use the ``#`` same-string symbol of
``vlt.file.findfilegroups``; here it is treated as the wildcard ``.*`` (all
files of an epoch come from one run directory).

MATLAB equivalent: src/ndi/+ndi/+setup/+file/+navigator/vhlab_np_imecdir.m

Python-specific notes:
    The epoch id is the run directory name, as in MATLAB. The stock Python
    ``ndi_file_navigator_epochdir`` names epochs differently from MATLAB's
    (``'epoch_' + md5`` rather than the directory name; recorded in
    ``ndi/file/ndi_matlab_python_bridge.yaml``), so in Python this
    navigator's ids do NOT equal those of the NI-DAQ epochdir epochs of the
    same run. Synchronization does not depend on that: the filematch rule
    pairs the epochs through their shared ``.nidq.meta`` and
    ``epochprobemap.txt`` files.
"""

from __future__ import annotations

import os
import re

from ....file.navigator import ndi_file_navigator
from ....file.navigator.epochdir import ndi_file_navigator_epochdir
from ....util.matlab_regex import matlab_to_python_regex

__all__ = ["ndi_setup_file_navigator_vhlab_np_imecdir"]

_IMEC_DIR_RE = re.compile(r"_imec\d+$")


class ndi_setup_file_navigator_vhlab_np_imecdir(ndi_file_navigator_epochdir):
    """Epochdir navigator for SpikeGLX runs with probe files in ``*_imecN``."""

    NDI_FILENAVIGATOR_CLASS = "ndi.setup.file.navigator.vhlab_np_imecdir"

    def epochid(
        self,
        epoch_number: int,
        epochfiles: list[str] | None = None,
    ) -> str:
        """Return the epoch identifier: the name of the run directory.

        The id is the name of the first-level run directory of the session
        that holds the epoch's files (e.g., ``'Epoch1_g0'``), even for files
        that are in a ``*_imecN`` subdirectory of it.
        """
        if epochfiles is None:
            epochfiles = self.getepochfiles_number(epoch_number)
        if ndi_file_navigator.isingested(epochfiles):
            return ndi_file_navigator.ingestedfiles_epochid(epochfiles)
        return self.rundirname(self.path(), epochfiles[0])

    def selectfilegroups_disk(self) -> list[list[str]]:
        """Find epoch file groups on disk.

        Returns one list of full-path file names per epoch. The files directly
        in the run directory are listed first, then those in its ``*_imecN``
        subdirectories. See the module docstring for the rules.
        """
        try:
            session_path = self.path()
        except ValueError:
            return []
        if not session_path or not os.path.isdir(session_path):
            return []

        filematch = self._fileparameters.get("filematch", [])
        if isinstance(filematch, str):
            filematch = [filematch]
        regexes = self._filematch2regex(filematch)

        epochfiles_disk: list[list[str]] = []
        for run in self._subdirs(session_path):
            run_path = os.path.join(session_path, run)
            top_files = self._matchingfiles(run_path, regexes)

            probe_files: list[str] = []
            for pdir in self._subdirs(run_path):
                if _IMEC_DIR_RE.search(pdir):
                    probe_files.extend(self._matchingfiles(os.path.join(run_path, pdir), regexes))

            if not probe_files:
                continue  # probe files are not in a *_imecN subdirectory

            group = top_files + probe_files
            if self._coversall(group, regexes):
                epochfiles_disk.append(group)
        return epochfiles_disk

    @staticmethod
    def rundirname(sessionPath: str, filename: str) -> str:
        """Name of the first-level session subdirectory holding FILENAME.

        MATLAB equivalent:
        ``ndi.setup.file.navigator.vhlab_np_imecdir.rundirname``.

        For a FILENAME inside SESSIONPATH, returns the name of the
        subdirectory of SESSIONPATH that contains it (at any depth). If
        FILENAME is not inside SESSIONPATH, returns the name of the directory
        that contains FILENAME.
        """
        prefix = str(sessionPath) + os.sep
        rel = str(filename)
        if rel.startswith(prefix):
            parts = rel[len(prefix) :].split(os.sep)
            if len(parts) >= 2:
                return parts[0]
        return os.path.basename(os.path.dirname(str(filename)))

    # -- private helpers (MATLAB: methods (Static, Access = private)) -------

    @staticmethod
    def _subdirs(rootdir: str) -> list[str]:
        """Sorted names of the immediate, non-hidden subdirectories of ROOTDIR."""
        try:
            entries = os.listdir(rootdir)
        except OSError:
            return []
        return sorted(
            e for e in entries if not e.startswith(".") and os.path.isdir(os.path.join(rootdir, e))
        )

    @staticmethod
    def _filematch2regex(filematch: list[str]) -> list[re.Pattern]:
        """Expand the ``#`` same-string symbol to ``.*`` and compile."""
        return [re.compile(matlab_to_python_regex(fm.replace("#", ".*"))) for fm in filematch]

    @staticmethod
    def _matchingfiles(rootdir: str, regexes: list[re.Pattern]) -> list[str]:
        """Full paths of the non-hidden files directly in ROOTDIR whose names
        match any of REGEXES, sorted by name."""
        try:
            entries = os.listdir(rootdir)
        except OSError:
            return []
        names = sorted(
            e
            for e in entries
            if not e.startswith(".") and not os.path.isdir(os.path.join(rootdir, e))
        )
        return [os.path.join(rootdir, n) for n in names if any(r.search(n) for r in regexes)]

    @staticmethod
    def _coversall(files: list[str], regexes: list[re.Pattern]) -> bool:
        """True if every regex matches the name of at least one file."""
        names = [os.path.basename(f) for f in files]
        return all(any(r.search(n) for n in names) for r in regexes)

    def __repr__(self) -> str:
        try:
            p = self.path()
        except ValueError:
            p = None
        return f"ndi_setup_file_navigator_vhlab_np_imecdir(path={p!r})"
