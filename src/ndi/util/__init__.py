"""
ndi.util - General utility functions for NDI.

MATLAB equivalent: +ndi/+util/

Provides utility functions for datestamp conversion, timeseries
downsampling, hex diffing/dumping, JSON rehydration, and table
cell unwrapping.

MATLAB GUI utilities (``choosefile``, ``choosefileordir``) and
MATLAB-specific helpers (``toolboxdir``) are intentionally not ported.
The ``+openminds`` sub-package is ported separately in
``ndi.openminds_convert``.
"""

from .classname import ndi_matlab_classname, ndi_python_classname
from .compare_dataset_summary import compareDatasetSummary
from .compare_session_summary import compareSessionSummary
from .dataset_summary import datasetSummary
from .datestamp2datetime import datestamp2datetime
from .downsampleTimeseries import downsampleTimeseries
from .experimentTOC import experimentTOC
from .getHexDiffFromFileObj import getHexDiffFromFileObj
from .hexDiff import hexDiff
from .hexDiffBytes import hexDiffBytes
from .hexDump import hexDump
from .matlab_regex import matlab_to_python_regex
from .rehydrateJSONNanNull import rehydrateJSONNanNull
from .removehiddenfilegroups import is_hidden_file, removehiddenfilegroups
from .session_summary import sessionSummary
from .sparse_array import readSparse, writeSparse
from .unwrapTableCellContent import unwrapTableCellContent

__all__ = [
    "ndi_matlab_classname",
    "ndi_python_classname",
    "compareDatasetSummary",
    "compareSessionSummary",
    "datasetSummary",
    "datestamp2datetime",
    "downsampleTimeseries",
    "experimentTOC",
    "getHexDiffFromFileObj",
    "hexDiff",
    "hexDiffBytes",
    "hexDump",
    "matlab_to_python_regex",
    "rehydrateJSONNanNull",
    "removehiddenfilegroups",
    "is_hidden_file",
    "readSparse",
    "writeSparse",
    "sessionSummary",
    "unwrapTableCellContent",
]
