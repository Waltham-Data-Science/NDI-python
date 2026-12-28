"""
ndi.daq.metadatareader.nielsenlab_stims - Nielsen ndi_gui_Lab stimulus metadata reader.

Reads stimulus parameters from Nielsen ndi_gui_Lab .mat files containing
an 'Analyzer' structure with stimulus conditions and trial ordering.

MATLAB equivalent: src/ndi/+ndi/+daq/+metadatareader/NielsenLabStims.m
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..metadatareader import ndi_daq_metadatareader
from .newstim_stims import _plain


def _check_name(name: Any, where: str) -> str:
    """*name*, if MATLAB could use it as a field name."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", name):
        raise ValueError(f"Invalid parameter name {name!r} found in {where}.")
    return name


def _extract_parameters(analyzer: Any) -> list[dict[str, Any]]:
    """The parameters of each condition of an Analyzer structure.

    MATLAB equivalent: the first output of
    ndi.setup.stimulus.kjnielsenlab.extractStimulusParameters. Its checks of
    the repeats' trial numbers, used for the display order only, are not made.

    Raises:
        ValueError: If the structure is not as expected.
    """
    if not isinstance(analyzer, dict):
        raise ValueError("Analyzer must be a scalar structure.")
    for field in ("M", "P", "loops"):
        if not isinstance(analyzer.get(field), dict):
            raise ValueError(f"Field 'Analyzer.{field}' must be a scalar structure.")
    param = analyzer["P"].get("param")
    if not isinstance(param, list):
        raise ValueError("Field 'Analyzer.P.param' must be a cell array.")
    conds = analyzer["loops"].get("conds")
    if not isinstance(conds, list):
        raise ValueError("Field 'Analyzer.loops.conds' must be a cell array.")

    # Later sources replace parameters of the same name in earlier ones.
    base = dict(analyzer["M"])
    for k, item in enumerate(param, start=1):
        if not isinstance(item, list) or len(item) < 3:
            raise ValueError(f"Expected at least 3 elements in Analyzer.P.param{{{k}}}.")
        base[_check_name(item[0], f"Analyzer.P.param{{{k}}}")] = item[2]

    parameters = []
    for i, cond in enumerate(conds, start=1):
        where = f"Analyzer.loops.conds{{{i}}}"
        if not isinstance(cond, dict):
            raise ValueError(f"{where} must be a scalar structure.")
        symbol, val = cond.get("symbol"), cond.get("val")
        if not isinstance(symbol, list) or not isinstance(val, list) or len(symbol) != len(val):
            raise ValueError(f"{where} needs 'symbol' and 'val' cell arrays of matching length.")
        parameters.append({**base, **{_check_name(s, where): v for s, v in zip(symbol, val)}})
    return parameters


class ndi_daq_metadatareader_NielsenLabStims(ndi_daq_metadatareader):
    """
    Metadata reader for Nielsen ndi_gui_Lab stimulus systems.

    Reads stimulus parameters from .mat files containing an 'Analyzer'
    structure. The Analyzer has:
    - M: Global parameters
    - P.param: Cell array of parameter definitions
    - loops.conds: Condition-specific parameter values

    Example:
        >>> reader = ndi_daq_metadatareader_NielsenLabStims()
        >>> params = reader.readmetadata(['data.rhd', 'analyzer.mat'])
    """

    ANALYZER_FILE_PATTERN = r"analyzer\.mat$"

    def __init__(
        self,
        tsv_pattern: str = "",
        identifier: str | None = None,
        session: Any | None = None,
        document: Any | None = None,
    ):
        super().__init__(
            tsv_pattern=tsv_pattern,
            identifier=identifier,
            session=session,
            document=document,
        )

    def readmetadata(
        self,
        epochfiles: list[str],
    ) -> list[dict[str, Any]]:
        """
        Read stimulus metadata from Nielsen ndi_gui_Lab files.

        Args:
            epochfiles: List of file paths for the epoch

        Returns:
            List of parameter dictionaries, one per condition
        """
        # With a file pattern, the matching file is read, as in MATLAB, and an
        # error in it is raised.
        if self._files_matching_pattern(epochfiles):
            return super().readmetadata(epochfiles)

        # Look for analyzer.mat
        analyzer_file = self._find_analyzer_file(epochfiles)
        if analyzer_file is None:
            return []

        return self._read_analyzer_mat(analyzer_file)

    def _find_analyzer_file(self, epochfiles: list[str]) -> str | None:
        """Find the analyzer .mat file in epoch files."""
        pattern = re.compile(self.ANALYZER_FILE_PATTERN, re.IGNORECASE)
        for f in epochfiles:
            if pattern.search(f):
                return f
        return None

    def readmetadatafromfile(self, filepath: str) -> list[dict[str, Any]]:
        """
        Read stimulus parameters from a Nielsen lab ``.analyzer`` file.

        Args:
            filepath: Path to the file, a MATLAB file with variable ``Analyzer``

        Returns:
            List of parameter dicts, one per condition

        Raises:
            ValueError: If the file has no usable ``Analyzer`` structure. The
                message names the file, because ingestion walks many epochs.
        """
        from scipy.io import loadmat

        try:
            # appendmat: the name ends in .analyzer, and is used as it is
            mat_data = loadmat(filepath, squeeze_me=False, struct_as_record=False, appendmat=False)
            if "Analyzer" not in mat_data:
                raise ValueError("The file does not contain an 'Analyzer' variable.")
            return _extract_parameters(_plain(mat_data["Analyzer"]))
        except ValueError as exc:
            raise ValueError(f"{exc} (while reading {filepath})") from exc

    def _read_analyzer_mat(self, filepath: str) -> list[dict[str, Any]]:
        """:meth:`readmetadatafromfile`, but empty for a missing file."""
        if not Path(filepath).is_file():
            return []
        return self.readmetadatafromfile(filepath)

    @staticmethod
    def extract_stimulus_parameters(
        analyzer: Any,
    ) -> list[dict[str, Any]]:
        """
        Extract stimulus parameters from an Analyzer structure.

        Consolidates parameters from global (M), parameter-list (P),
        and condition-specific (loops.conds) fields into per-condition
        parameter dicts.

        Args:
            analyzer: MATLAB Analyzer struct, as ``scipy.io.loadmat`` returns
                it with ``squeeze_me=False, struct_as_record=False``, or the
                same contents as nested dicts and lists

        Returns:
            List of parameter dicts, one per condition; empty if ``analyzer``
            is not a usable structure
        """
        try:
            return _extract_parameters(_plain(analyzer))
        except ValueError:
            return []

    @staticmethod
    def extract_display_order(analyzer: Any) -> list[int]:
        """
        Extract display order (trial-to-condition mapping) from Analyzer.

        Args:
            analyzer: MATLAB Analyzer struct

        Returns:
            List mapping trial number to condition index (0-based)
        """
        import numpy as np

        display_order = []
        try:
            if "loops" in analyzer.dtype.names:
                loops = analyzer["loops"]
                if hasattr(loops, "dtype") and "conds" in loops.dtype.names:
                    conds = loops["conds"]
                    if hasattr(conds, "__len__"):
                        for cond_idx, cond in enumerate(conds):
                            if hasattr(cond, "dtype") and "repeats" in cond.dtype.names:
                                repeats = cond["repeats"]
                                if hasattr(repeats, "__len__"):
                                    for rep in repeats:
                                        if hasattr(rep, "dtype") and "trialno" in rep.dtype.names:
                                            trialno = rep["trialno"]
                                            if isinstance(trialno, np.ndarray):
                                                trialno = trialno.item()
                                            display_order.append((int(trialno), cond_idx))

            # Sort by trial number and return condition indices
            display_order.sort(key=lambda x: x[0])
            return [cond_idx for _, cond_idx in display_order]
        except Exception:
            return []

    def __repr__(self) -> str:
        return f"ndi_daq_metadatareader_NielsenLabStims(id='{self.id[:8]}...')"
