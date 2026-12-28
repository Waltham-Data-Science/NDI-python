"""
ndi.daq.metadatareader.newstim_stims - NewStim stimulus metadata reader.

Reads stimulus parameters from NewStim visual stimulus computer outputs.
NewStim stores stimulus scripts as .mat files with a 'saveScript'
variable containing the stimulus script object.

MATLAB equivalent: src/ndi/+ndi/+daq/+metadatareader/NewStimStims.m

Python-specific Notes:
    MATLAB asks each stimulus object for its parameters with NewStim's
    ``getparameters``. The NewStim classes have no Python port
    (vhlab-NewStim-python holds no functions yet), so here the parameters are
    always read from the saved object, which is what MATLAB itself does when
    ``getparameters`` fails; see :meth:`stimParameters`.

    Values are plain Python numbers, strings, lists and dicts, because the
    parameters are written to JSON when an epoch is ingested. A MATLAB row or
    column vector is a list and a matrix is a list of rows.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import validate_call

from ..metadatareader import ndi_daq_metadatareader


def _is_object(value: Any) -> bool:
    """True for a scalar MATLAB object, as loadmat returns it unsqueezed."""
    return getattr(value, "classname", None) is not None and np.size(value) == 1


def _is_struct(value: Any) -> bool:
    """True for a scalar MATLAB structure, as loadmat returns it unsqueezed."""
    return (
        isinstance(value, np.ndarray)
        and not _is_object(value)
        and value.size == 1
        and value.dtype == object
        and hasattr(value.ravel()[0], "_fieldnames")
    )


def _raw_fields(value: Any) -> dict[str, Any]:
    """The fields of a scalar MATLAB object or structure, not converted."""
    record = value.ravel()[0]
    return {name: getattr(record, name) for name in record._fieldnames}


def _plain(value: Any) -> Any:
    """A loaded MATLAB value as plain Python; objects are left as they are."""
    if _is_object(value):
        return value
    if _is_struct(value):
        return {name: _plain(v) for name, v in _raw_fields(value).items()}
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype.kind in "US":  # char: one string per row
        rows = [str(row) for row in value.ravel()]
        return rows[0] if len(rows) == 1 else (rows or "")
    if value.dtype == object:  # cell array, or structure array
        return [
            (
                {name: _plain(getattr(v, name)) for name in v._fieldnames}
                if hasattr(v, "_fieldnames")
                else _plain(v)
            )
            for v in value.ravel(order="F")
        ]
    if value.size == 1:
        return value.item()
    if value.ndim == 2 and 1 in value.shape:
        return value.ravel().tolist()
    return value.tolist() if value.size else []


class ndi_daq_metadatareader_NewStimStims(ndi_daq_metadatareader):
    """
    Metadata reader for NewStim stimulus systems.

    Reads stimulus parameters from NewStim .mat files containing
    stimulus script data (stimscripts with timing information).

    The reader looks for a file matching 'stims.mat' (or a custom
    pattern) in each epoch's file list, loads the stimulus script,
    and extracts parameters for each stimulus condition.

    Example:
        >>> reader = ndi_daq_metadatareader_NewStimStims()
        >>> params = reader.readmetadata(['data.rhd', 'stims.mat'])
    """

    STIM_FILE_PATTERN = r"stims\.mat$"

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
        Read stimulus metadata from NewStim files.

        Looks for a stims.mat file in the epoch file list and reads
        the stimulus script to extract parameters.

        Args:
            epochfiles: List of file paths for the epoch

        Returns:
            List of parameter dictionaries, one per stimulus

        Raises:
            ValueError: If the file cannot be read as a NewStim record
        """
        # With a file pattern, the matching file is read, as in MATLAB. An
        # error while reading it is not hidden by reading another file: for
        # the projector stimulus computer that would give the parameters of
        # the visual stimulus computer's stims.mat.
        pattern = self._tab_separated_file_parameter
        if pattern and any(re.search(pattern, f, re.IGNORECASE) for f in epochfiles):
            return super().readmetadata(epochfiles)

        # Look for stims.mat
        stim_file = self._find_stim_file(epochfiles)
        if stim_file is None:
            return []

        return self._read_newstim_mat(stim_file)

    def readmetadatafromfile(self, filepath: str) -> list[dict[str, Any]]:
        """
        Read in metadata from the file that is identified.

        The file is usually ``stims.mat``. It can be another NewStim record
        (for example ``stims_alt.mat``, saved by a second, projector stimulus
        computer); its ``saveScript`` is used in the same way.

        Stimuli that show an image file (a ``dirname`` parameter, as in
        flashimageseqstim) also get the parameters encoded in the file name;
        see :meth:`imageNameParameters`.

        Args:
            filepath: Path to the NewStim .mat file

        Returns:
            List of parameter dictionaries, one per stimulus

        Raises:
            ValueError: If the file has no saved stimulus script, or the
                parameters of a stimulus cannot be found.
        """
        from scipy.io import loadmat

        # Not squeezed: loadmat drops the class of a squeezed MATLAB object,
        # and with it the difference between an object and a structure.
        mat_data = loadmat(filepath, squeeze_me=False, struct_as_record=False)
        if "saveScript" not in mat_data:
            raise ValueError(f"{filepath} has no variable saveScript.")
        try:
            return self._extract_script_parameters(mat_data["saveScript"])
        except ValueError as exc:
            raise ValueError(f"{exc} (while reading {filepath})") from exc

    @staticmethod
    def stimParameters(stim: Any) -> dict[str, Any]:
        """
        The parameters of a NewStim stimulus.

        They are read from the saved object: the first structure-valued field
        with more than 3 fields (for example, ``PSparams`` of a periodicstim).
        MATLAB calls ``getparameters`` first and does this when that fails;
        see the module documentation.

        Args:
            stim: A stimulus object, as ``scipy.io.loadmat`` returns it with
                ``squeeze_me=False, struct_as_record=False``

        Returns:
            Parameter dict. A parameter that holds an object is not converted;
            see :meth:`nestedStimulusParameters`.

        Raises:
            ValueError: If the object has no such field.
        """
        if _is_object(stim):
            for value in _raw_fields(stim).values():
                if _is_struct(value) and len(_raw_fields(value)) > 3:
                    return _plain(value)
        raise ValueError(
            f"Cannot find the parameters of a {getattr(stim, 'classname', type(stim).__name__)} "
            "stimulus in its saved object; reading them needs NewStim's getparameters, which "
            "has no Python port."
        )

    @staticmethod
    def nestedStimulusParameters(p: Any) -> Any:
        """
        Replace stimulus objects inside parameters by their parameters.

        Some NewStim stimuli hold another stimulus in a parameter: a plaid is
        a periodicstim whose ``ps_add`` parameter is a second periodicstim
        (the added grating). An object cannot be stored in an NDI document, so
        each field of ``p`` that holds an object is replaced by that object's
        parameters (see :meth:`stimParameters`), and the same is done inside
        them. For a plaid, ``p["ps_add"]["angle"]`` and
        ``p["ps_add"]["contrast"]`` are then the second grating's angle and
        contrast.
        """
        cls = ndi_daq_metadatareader_NewStimStims
        if not isinstance(p, dict):
            return p
        out = {}
        for name, value in p.items():
            if _is_object(value):
                try:
                    value = cls.stimParameters(value)
                except ValueError:
                    value = {k: _plain(v) for k, v in _raw_fields(value).items()}
            out[name] = cls.nestedStimulusParameters(value)
        return out

    @staticmethod
    @validate_call
    def imageNameParameters(imageFile: str) -> dict[str, Any]:
        """
        Parameters encoded in the name of a stimulus image file.

        Returns a dict with ``imageFile`` (the file name, without its folder)
        and, for each NAME_VALUE pair in the file name whose value is a
        number, ``image_NAME`` with that number. For example,
        ``/Volumes/remote/2017-05-19/ChR2Masks/Center_90_PreferredC_0_OrthoC_10_OriRange_15_.bmp``
        gives imageFile = 'Center_90_PreferredC_0_OrthoC_10_OriRange_15_.bmp',
        image_Center = 90, image_PreferredC = 0, image_OrthoC = 10 and
        image_OriRange = 15.
        """
        # the folder can be a path from another computer, so split on both separators
        name = re.split(r"[\\/]", imageFile)[-1]
        q: dict[str, Any] = {"imageFile": name}
        stem = name.rpartition(".")[0] if "." in name else name
        for key, value in re.findall(
            r"([A-Za-z][A-Za-z0-9]*)_(-?[0-9]+(?:\.[0-9]+)?)(?=_|\Z)", stem
        ):
            if len("image_" + key) <= 63:  # MATLAB's isvarname
                q["image_" + key] = float(value)
        return q

    def _find_stim_file(self, epochfiles: list[str]) -> str | None:
        """Find the NewStim .mat file in epoch files."""
        pattern = re.compile(self.STIM_FILE_PATTERN, re.IGNORECASE)
        for f in epochfiles:
            if pattern.search(f):
                return f
        return None

    def _read_newstim_mat(self, filepath: str) -> list[dict[str, Any]]:
        """
        Read stimulus parameters from a NewStim .mat file.

        Args:
            filepath: Path to stims.mat file

        Returns:
            List of parameter dicts; empty if there is no such file
        """
        if not Path(filepath).is_file():
            return []
        return self.readmetadatafromfile(filepath)

    @classmethod
    def _extract_script_parameters(cls, script_data: Any) -> list[dict[str, Any]]:
        """
        Extract the parameters of each stimulus of a NewStim script object.

        Args:
            script_data: The saveScript object

        Returns:
            List of parameter dicts; empty if ``script_data`` is empty

        Raises:
            ValueError: If ``script_data`` is not a stimulus script.
        """
        if np.size(script_data) == 0:
            return []

        parameters = []
        for stim in cls._script_stims(script_data).ravel(order="F"):
            p = cls.nestedStimulusParameters(cls.stimParameters(stim))
            if isinstance(p.get("dirname"), str):
                for name, value in cls.imageNameParameters(p["dirname"]).items():
                    p.setdefault(name, value)
            parameters.append(p)
        return parameters

    @staticmethod
    def _script_stims(script: Any) -> np.ndarray:
        """The ``Stims`` cell array of a stimscript (NewStim's ``get(script)``).

        A subclass such as periodicscript saves the stimscript it inherits
        from as an object in one of its fields.
        """
        while _is_object(script):
            fields = _raw_fields(script)
            if "Stims" in fields:
                return fields["Stims"]
            script = next((v for v in fields.values() if _is_object(v)), None)
        raise ValueError("saveScript is not a NewStim stimulus script.")

    def __repr__(self) -> str:
        return f"ndi_daq_metadatareader_NewStimStims(id='{self.id[:8]}...')"
