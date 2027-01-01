"""
ndi.fun - Utility functions for NDI.

MATLAB equivalent: +ndi/+fun/

Provides document, epoch, file, data, stimulus, session, dataset,
and probe utilities.
"""

from __future__ import annotations

import sys

from .._contributed import contributed_folders

# Other repositories can add to this package; see ndi.calc.
__path__ = [*__path__, *contributed_folders(sys.path, "fun")]

from . import (
    calc,  # noqa: F401 — make ndi.fun.calc accessible
    ensemble,  # noqa: F401 — make ndi.fun.ensemble accessible
    export,  # noqa: F401 — make ndi.fun.export accessible
    file,  # noqa: F401 — make ndi.fun.file accessible
    probe,  # noqa: F401 — make ndi.fun.probe accessible
    stimulus,  # noqa: F401 — make ndi.fun.stimulus accessible
    text,  # noqa: F401 — make ndi.fun.text accessible
)
from .plot import plot_extracellular_spikeshapes
from .text import parse_text, parseText
from .utils import (
    channelname2prefixnumber,
    find_calc_directories,
    identifier,
    name2variable_name,
    name2variableName,
    parallel_workers,
    parallelWorkers,
    pseudorandomint,
    timestamp,
)

__all__ = [
    "channelname2prefixnumber",
    "find_calc_directories",
    "identifier",
    "plot_extracellular_spikeshapes",
    "name2variableName",
    "name2variable_name",
    "parallelWorkers",
    "parallel_workers",
    "parseText",
    "parse_text",
    "probe",
    "pseudorandomint",
    "timestamp",
]
