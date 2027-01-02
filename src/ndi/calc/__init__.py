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

The same holds for ``ndi.fun`` and ``ndi.test``, and for ``ndi`` itself, to
which a repository can add a whole package such as ``ndi.viz``.
"""

import sys

from .._contributed import contributed_folders

# NDI's own folder stays first, so nothing here can be replaced from outside.
__path__ = [*__path__, *contributed_folders(sys.path, "calc")]

from . import example, stimulus
from .tuning_fit import ndi_calc_tuning__fit

__all__ = ["example", "stimulus", "ndi_calc_tuning__fit"]
