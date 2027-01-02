"""Folders that other repositories add to NDI's packages. Python only.

MATLAB merges every ``+ndi`` folder on its path, so NDIcalc-vis-matlab can add
``+ndi/+viz`` or ``+ndi/+calc/+vis``. Python does not: a package has the
folders in its ``__path__``. A wheel is unpacked into NDI's own folder and
needs no help; this is for a checkout or an editable install, whose folder is
elsewhere.
"""

from __future__ import annotations

from pathlib import Path


def contributed_folders(path: list[str], *package: str) -> list[str]:
    """The folders ``ndi/<package>`` that other repositories have on PATH.

    Only folders without an ``__init__.py``, in themselves or in the folders
    above them up to ``ndi/``, are taken. ``pkgutil.extend_path`` is not used
    because it would also merge in a second copy of NDI (an old install behind
    a checkout, say), whose leftover modules would then be imported without a
    word.

    Args:
        path: The folders to look in, such as ``sys.path``.
        package: The names below ``ndi``, such as ``"calc"``. None for
            ``ndi`` itself.
    """
    folders: list[str] = []
    for entry in path:
        folder = Path(entry or ".").resolve() / "ndi"
        levels = [folder]
        for name in package:
            folder = folder / name
            levels.append(folder)
        if (
            folder.is_dir()
            and not any((level / "__init__.py").exists() for level in levels)
            and str(folder) not in folders
        ):
            folders.append(str(folder))
    return folders
