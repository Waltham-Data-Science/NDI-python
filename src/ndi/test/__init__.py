"""Tools for testing NDI itself on real data.

MATLAB equivalent: the shipped helpers of +ndi/+test (MATLAB's own unit tests
live in tests/, as Python's do).
"""

import sys

from .._contributed import contributed_folders

# Other repositories can add to this package; see ndi.calc.
__path__ = [*__path__, *contributed_folders(sys.path, "test")]
