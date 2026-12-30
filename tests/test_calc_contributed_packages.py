"""Another repository can add a package to ndi.calc, as in MATLAB.

Each case runs in a fresh interpreter, because ndi.calc looks for the folders
once, when it is imported.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _run(code: str, *folders: Path) -> subprocess.CompletedProcess:
    path = os.pathsep.join(str(f) for f in (SRC, *folders))
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_contributed_calculator_is_imported_and_works(tmp_path):
    _write(
        tmp_path / "ndi/calc/fakevis/__init__.py",
        "from ndi.calc.tuning_fit import ndi_calc_tuning__fit\n"
        "class fake_tuning(ndi_calc_tuning__fit):\n"
        "    def calculate(self, parameters): return []\n"
        "    def generate_mock_parameters(self, scope, index): return {}, [], None, None\n",
    )
    done = _run(
        "from ndi.calc.fakevis import fake_tuning\n"
        "import ndi\n"
        "assert isinstance(fake_tuning(), ndi.ndi_calculator)\n"
        "from ndi.calc.stimulus import ndi_calc_stimulus_tuningcurve\n",
        tmp_path,
    )
    assert done.returncode == 0, done.stderr


def test_ndi_own_packages_cannot_be_replaced(tmp_path):
    _write(tmp_path / "ndi/calc/stimulus/__init__.py", "raise RuntimeError('replaced')\n")
    done = _run(
        "import ndi.calc.stimulus as s; print(s.__file__)",
        tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()).is_relative_to(SRC)


@pytest.mark.parametrize("marker", ["ndi/__init__.py", "ndi/calc/__init__.py"])
def test_a_second_copy_of_ndi_is_not_merged(tmp_path, marker):
    _write(tmp_path / marker)
    _write(tmp_path / "ndi/calc/leftover/__init__.py")
    done = _run("import ndi.calc.leftover", tmp_path)
    assert done.returncode != 0
    assert "No module named 'ndi.calc.leftover'" in done.stderr
