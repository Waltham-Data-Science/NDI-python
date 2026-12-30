"""
ndi.calc - NDI calculator implementations.

Contains concrete calculator classes organized by domain.

Submodules:
    example: Example/demo calculators (ndi_calc_example_simple)
    stimulus: Stimulus tuning calculators (ndi_calc_stimulus_tuningcurve)

OTHER REPOSITORIES CAN ADD TO THIS PACKAGE, as they can to MATLAB's
``+ndi/+calc``: NDIcalc-vis-python may provide ``ndi.calc.vis``. Such a
repository has a folder ``ndi/calc/<name>/`` with an ``__init__.py`` in
``<name>`` and NONE in ``ndi/`` or ``ndi/calc/``. Those two files belong to
NDI-python; one that ships its own would overwrite them when installed, and is
taken for a second copy of NDI and ignored when it is not. Its document
definitions are found separately, through the ``ndi.calc`` entry point (see
:func:`ndi.fun.find_calc_directories`).
"""

import sys
from pathlib import Path


def _contributed_folders(path: list[str]) -> list[str]:
    """The ``ndi/calc`` folders that other repositories have on PATH.

    Python only. A wheel is unpacked into this very folder and needs no help;
    this is for a checkout or an editable install, whose folder is elsewhere.

    ``pkgutil.extend_path`` is not used because it would also merge in a
    second copy of NDI (an old install behind a checkout, say), whose
    leftover modules would then be imported without a word.
    """
    folders = []
    for entry in path:
        calc = Path(entry or ".").resolve() / "ndi" / "calc"
        if (
            calc.is_dir()
            and not (calc / "__init__.py").exists()
            and not (calc.parent / "__init__.py").exists()
            and str(calc) not in folders
        ):
            folders.append(str(calc))
    return folders


# NDI's own folder stays first, so nothing here can be replaced from outside.
__path__ = [*__path__, *_contributed_folders(sys.path)]

from . import example, stimulus
from .tuning_fit import ndi_calc_tuning__fit

__all__ = ["example", "stimulus", "ndi_calc_tuning__fit"]
