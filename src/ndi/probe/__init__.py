"""
ndi.probe - Specialized element for measurement devices.

This module provides the ndi_probe class that represents measurement
or stimulation devices in neuroscience experiments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..element import ndi_element
from ..epoch.epochprobemap import ndi_epoch_epochprobemap
from ..time import ndi_time_clocktype


class ndi_probe(ndi_element):
    """
    Specialized element for measurement/stimulation devices.

    ndi_probe represents a physical or virtual device that records or
    stimulates (e.g., electrodes, optical fibers, cameras). Probes
    build their epoch tables by matching epochprobemap entries from
    DAQ systems.

    Unlike generic Elements, Probes:
    - Build epochs from device epochprobemaps (not registered epochs)
    - Return False from issyncgraphroot() to continue graph traversal
    - Match by name, reference, type, and subject against device probe maps
      (probes with the same name, reference, and type but different
      subjects are different probes)

    Attributes:
        Inherits all from ndi_element

    Example:
        >>> probe = ndi_probe(
        ...     session=my_session,
        ...     name='electrode1',
        ...     reference=1,
        ...     type='n-trode',
        ...     subject_id='subj_001',
        ... )
        >>> et, hash_val = probe.epochtable()
    """

    def __init__(
        self,
        session: Any | None = None,
        name: str = "",
        reference: int = 0,
        type: str = "",
        subject_id: str = "",
        identifier: str | None = None,
        document: Any | None = None,
    ):
        """
        Create a new ndi_probe.

        Args:
            session: ndi_session object with database access
            name: ndi_probe name (no whitespace allowed)
            reference: Reference number (non-negative integer)
            type: ndi_probe type identifier (no whitespace)
            subject_id: ndi_subject document ID
            identifier: Optional unique identifier
            document: Optional document to load from
        """
        # MATLAB probe constructor sets direct=True (inputs{6}=1)
        # and has no underlying_element
        super().__init__(
            session=session,
            name=name,
            reference=reference,
            type=type,
            underlying_element=None,
            direct=True,
            subject_id=subject_id,
            dependencies=None,
            identifier=identifier,
            document=document,
        )

    # =========================================================================
    # ndi_epoch_epochset Overrides
    # =========================================================================

    def buildepochtable(self) -> list[dict[str, Any]]:
        """
        Build epoch table from DAQ system epochprobemaps.

        Scans all DAQ systems in the session and collects epochs
        where the epochprobemap matches this probe's name, reference,
        and type.

        Returns:
            List of epoch table entries
        """
        if self._session is None:
            return []

        # Get all DAQ systems from session
        daqsystems = self._get_daqsystems()

        et = []
        epoch_number = 0

        subjectStrings = self.subjectmatchstrings()  # look up the subject once

        for daqsys in daqsystems:
            # Get device epoch table
            device_et = daqsys.epochtable()
            daqsys_name = getattr(daqsys, "name", getattr(daqsys, "_name", ""))

            for device_entry in device_et:
                # Check if any epochprobemap matches this probe
                epochprobemaps = device_entry.get("epochprobemap", [])
                matching_epm = self._find_matching_epochprobemap(epochprobemaps, subjectStrings)

                if matching_epm is not None:
                    # Only include if the matching epochprobemap's device
                    # belongs to this DAQ system
                    epm_devicename = ""
                    if hasattr(matching_epm, "devicename"):
                        epm_devicename = matching_epm.devicename
                    elif hasattr(matching_epm, "devicestring"):
                        parts = matching_epm.devicestring.split(":")
                        epm_devicename = parts[0] if parts else ""

                    if epm_devicename.lower() != daqsys_name.lower():
                        continue

                    epoch_number += 1

                    # Get clock and timing info from device entry
                    epoch_clock = device_entry.get("epoch_clock", [])
                    t0_t1 = device_entry.get("t0_t1", [])

                    et.append(
                        {
                            "epoch_number": epoch_number,
                            "epoch_id": device_entry.get("epoch_id", ""),
                            "epoch_session_id": device_entry.get("epoch_session_id", ""),
                            "epochprobemap": [matching_epm],
                            "epoch_clock": epoch_clock,
                            "t0_t1": t0_t1,
                            "underlying_epochs": {
                                "underlying": daqsys,
                                "epoch_id": device_entry.get("epoch_id", ""),
                                "epoch_session_id": device_entry.get("epoch_session_id", ""),
                                "epochprobemap": epochprobemaps,
                                "epoch_clock": epoch_clock,
                                "t0_t1": t0_t1,
                            },
                        }
                    )

        # Sort by epoch_id alphanumerically to match MATLAB behavior
        et.sort(key=lambda e: e.get("epoch_id", ""))

        # Renumber after sorting
        for i, entry in enumerate(et):
            entry["epoch_number"] = i + 1

        return et

    def _get_daqsystems(self) -> list[Any]:
        """Get all DAQ systems from the session."""
        if self._session is None:
            return []

        # Check if session has a method to get DAQ systems
        if hasattr(self._session, "getdaqsystems"):
            return self._session.getdaqsystems()

        if hasattr(self._session, "daqsystems"):
            return self._session.daqsystems

        # Fall back to querying database
        from ..query import ndi_query

        q = ndi_query("").isa("daqsystem")
        docs = self._session.database_search(q)

        # Load ndi_daq_system objects from documents using the session's
        # _document_to_object which creates the correct subclass (e.g.
        # ndi_daq_system_mfdaq for MFDAQ systems).
        systems = []
        for doc in docs:
            try:
                if hasattr(self._session, "_document_to_object"):
                    obj = self._session._document_to_object(doc)
                else:
                    from ..daq.system import ndi_daq_system

                    obj = ndi_daq_system(session=self._session, document=doc)
                if obj is not None:
                    systems.append(obj)
            except Exception:
                pass

        return systems

    def _find_matching_epochprobemap(
        self,
        epochprobemaps: list[Any],
        subjectStrings: list[str] | None = None,
    ) -> ndi_epoch_epochprobemap | None:
        """
        Find an epochprobemap matching this probe.

        Args:
            epochprobemaps: List of probe maps to search
            subjectStrings: Output of :meth:`subjectmatchstrings`, computed by
                the caller once per probe. ``None`` looks it up here.

        Returns:
            Matching ndi_epoch_epochprobemap or None
        """
        # Normalize to list — some code paths return a single object
        if not isinstance(epochprobemaps, (list, tuple)):
            epochprobemaps = [epochprobemaps]
        if subjectStrings is None:
            subjectStrings = self.subjectmatchstrings()
        for epm in epochprobemaps:
            if not self._epochprobemapmatch_one(epm, subjectStrings):
                continue
            # Handle both ndi_epoch_epochprobemap objects and dicts
            if isinstance(epm, ndi_epoch_epochprobemap):
                return epm
            if isinstance(epm, dict):
                return ndi_epoch_epochprobemap.from_dict(epm)
            return ndi_epoch_epochprobemap(
                name=epm.name,
                reference=epm.reference,
                type=epm.type,
                devicestring=getattr(epm, "devicestring", ""),
                subjectstring=getattr(epm, "subjectstring", ""),
            )

        return None

    def epochsetname(self) -> str:
        """Return the name of this epoch set."""
        return f"probe: {self._name} | {self._reference}"

    def issyncgraphroot(self) -> bool:
        """
        Check if this probe is a sync graph root.

        Probes return False to continue graph traversal to
        underlying DAQ systems.

        Returns:
            False (continue traversal)
        """
        return False

    # =========================================================================
    # ndi_probe-specific Methods
    # =========================================================================

    def probestring(self) -> str:
        """
        Format probe as human-readable string.

        MATLAB equivalent: ndi.probe.probestring

        Returns:
            String in format "name | reference | type"
        """
        return f"{self._name} | {self._reference} | {self._type}"

    def epochprobemapmatch(
        self,
        epochprobemap: Any,
        subjectStrings: list[str] | None = None,
    ) -> bool | list[bool]:
        """
        Check if an epochprobemap record matches this probe.

        MATLAB equivalent: ndi.probe/epochprobemapmatch

        A record matches if its name, reference, and type (case-insensitive)
        match the probe and its subject matches the probe's subject. The
        record's subjectstring may be either the subject's local identifier or
        the ID of the subject document. The subject is not checked (the old
        behaviour is kept) when the probe has no subject_id, when the probe's
        subject document is not found in the session, or when the record's
        subjectstring is empty.

        Args:
            epochprobemap: ndi_epoch_epochprobemap (or dict / object with
                name, reference, type, subjectstring) to check, or a list of
                them.
            subjectStrings: Output of :meth:`subjectmatchstrings`. If omitted
                it is looked up in the database; callers that test many
                records should compute it once and pass it in.

        Returns:
            True/False for a single record; a list with one bool per record
            if ``epochprobemap`` is a list or tuple (MATLAB returns a logical
            row vector).
        """
        if subjectStrings is None:
            subjectStrings = self.subjectmatchstrings()
        if isinstance(epochprobemap, (list, tuple)):
            return [self._epochprobemapmatch_one(e, subjectStrings) for e in epochprobemap]
        return self._epochprobemapmatch_one(epochprobemap, subjectStrings)

    def _epochprobemapmatch_one(self, epm: Any, subjectStrings: list[str]) -> bool:
        """Match one epochprobemap record on name, reference, type and subject."""
        name = _epm_field(epm, "name")
        reference = _epm_field(epm, "reference")
        etype = _epm_field(epm, "type")
        if name is None or etype is None:
            return False
        b = (
            name == self._name
            and reference == self._reference
            and str(etype).lower() == str(self._type).lower()
        )
        if b and subjectStrings:
            b = ndi_probe.subjectstringmatch([epm], subjectStrings)[0]
        return bool(b)

    def subjectmatchstrings(self) -> list[str]:
        """
        Strings that identify this probe's subject in an epochprobemap.

        MATLAB equivalent: ndi.probe/subjectmatchstrings

        Returns the strings that an epochprobemap record's subjectstring may
        hold to refer to the subject of this probe: the subject document ID
        (``subject_id``) and, if the subject document is found in the session,
        its local identifier.

        If the probe has no subject_id, has no session, or its subject
        document is not found in the session, the list is empty, which means
        the subject should not be checked when matching epochprobemap records.

        Returns:
            List of subject strings (possibly empty).
        """
        subjectId = self._subject_id
        if not subjectId or self._session is None:
            return []
        from ..query import ndi_query

        subjectDocs = self._session.database_search(
            ndi_query("base.id", "exact_string", subjectId, "")
        )
        if not subjectDocs:
            return []  # subject not known; do not check it
        subjectStrings = [str(subjectId)]
        for doc in subjectDocs:
            props = getattr(doc, "document_properties", doc)
            subj = props.get("subject", None) if isinstance(props, dict) else None
            if isinstance(subj, dict):
                localId = subj.get("local_identifier", "")
                if localId:
                    subjectStrings.append(str(localId))
        return subjectStrings

    def getcache(self) -> tuple[Any | None, str]:
        """
        Return the cache and key for this probe.

        MATLAB equivalent: ndi.probe/getcache

        The key is the ndi_element key with the probe's subject_id appended,
        because probes with the same name, reference, and type but different
        subjects are different probes with different epoch tables.

        Returns:
            Tuple of (cache_object, cache_key)
        """
        cache, key = super().getcache()
        if key and self._subject_id:
            key = f"{key} | {self._subject_id}"
        return cache, key

    def getchanneldevinfo(
        self,
        epoch_number: int,
    ) -> dict[str, Any]:
        """
        Get device and channel information for an epoch.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            Dict with:
            - daqsystem: The DAQ system object
            - device_epochnumber: ndi_epoch_epoch number in device
            - channels: Channel mappings
        """
        et, _ = self.epochtable()

        if epoch_number < 1 or epoch_number > len(et):
            raise IndexError(f"ndi_epoch_epoch {epoch_number} out of range (1..{len(et)})")

        entry = et[epoch_number - 1]
        underlying = entry.get("underlying_epochs", {})

        return {
            "daqsystem": underlying.get("underlying"),
            "device_epoch_id": underlying.get("epoch_id"),
            "device_epoch_number": entry.get("epoch_number", epoch_number),
            "epochprobemap": entry.get("epochprobemap", []),
        }

    # =========================================================================
    # ndi_element overrides
    # =========================================================================

    def ndi_element_class(self) -> str:
        """Return the NDI element class name for document storage.

        MATLAB equivalent: ``class(ndi_probe_obj)``

        Returns ``'ndi.probe'``.  Subclasses (e.g.
        ``ndi_probe_timeseries_mfdaq``) override this to return their own
        MATLAB class name.

        Returns:
            MATLAB class name string.
        """
        return "ndi.probe"

    # =========================================================================
    # Static Methods
    # =========================================================================

    @staticmethod
    def subjectstringmatch(epochprobemap: Any, subjectStrings: list[str]) -> list[bool]:
        """
        Do epochprobemap records refer to a given subject?

        MATLAB equivalent: ndi.probe.subjectstringmatch

        Args:
            epochprobemap: An epochprobemap record, or a list of them.
            subjectStrings: Strings that identify the subject (see
                :meth:`subjectmatchstrings`).

        Returns:
            One bool per record. An entry is True if the record's
            subjectstring exactly matches one of ``subjectStrings``, or if the
            record's subjectstring is empty or absent (no subject given, so not
            checked). If ``subjectStrings`` is empty every entry is True.
        """
        if not isinstance(epochprobemap, (list, tuple)):
            epochprobemap = [epochprobemap]
        if not subjectStrings:
            return [True] * len(epochprobemap)
        b = []
        for epm in epochprobemap:
            s = _epm_field(epm, "subjectstring")
            if s is None or (hasattr(s, "__len__") and len(s) == 0):
                b.append(True)
            else:
                b.append(isinstance(s, str) and s in subjectStrings)
        return b

    @staticmethod
    def buildmultipleepochtables(
        probes: list[ndi_probe],
        session: Any,
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Build epoch tables for multiple probes efficiently.

        Loads DAQ systems once and builds all probe epoch tables,
        avoiding redundant database queries.

        Args:
            probes: List of ndi_probe objects
            session: ndi_session object

        Returns:
            Dict mapping probe.id to epoch table
        """
        # Get DAQ systems once
        if hasattr(session, "getdaqsystems"):
            daqsystems = session.getdaqsystems()
        elif hasattr(session, "daqsystems"):
            daqsystems = session.daqsystems
        else:
            from ..query import ndi_query

            q = ndi_query("").isa("daqsystem")
            docs = session.database_search(q)
            from ..daq.system import ndi_daq_system

            daqsystems = []
            for doc in docs:
                try:
                    sys = ndi_daq_system(session=session, document=doc)
                    daqsystems.append(sys)
                except Exception:
                    pass

        # Build device epoch tables once
        device_tables = {}
        for daqsys in daqsystems:
            device_tables[id(daqsys)] = {
                "system": daqsys,
                "epochtable": daqsys.epochtable(),
            }

        # Build epoch tables for each probe
        result = {}
        for probe in probes:
            et = []
            epoch_number = 0
            # Probes that share a name, reference, and type but have different
            # subjects must each match only their own subject's records.
            subjectStrings = probe.subjectmatchstrings()

            for _daqsys_id, device_info in device_tables.items():
                daqsys = device_info["system"]
                device_et = device_info["epochtable"]
                daqsys_name = getattr(daqsys, "name", getattr(daqsys, "_name", ""))

                for device_entry in device_et:
                    epochprobemaps = device_entry.get("epochprobemap", [])
                    matching_epm = probe._find_matching_epochprobemap(
                        epochprobemaps, subjectStrings
                    )

                    if matching_epm is not None:
                        # Only include if the matching epochprobemap's device
                        # belongs to this DAQ system
                        epm_devicename = ""
                        if hasattr(matching_epm, "devicename"):
                            epm_devicename = matching_epm.devicename
                        elif hasattr(matching_epm, "devicestring"):
                            parts = matching_epm.devicestring.split(":")
                            epm_devicename = parts[0] if parts else ""

                        if epm_devicename.lower() != daqsys_name.lower():
                            continue

                        epoch_number += 1
                        et.append(
                            {
                                "epoch_number": epoch_number,
                                "epoch_id": device_entry.get("epoch_id", ""),
                                "epoch_session_id": device_entry.get("epoch_session_id", ""),
                                "epochprobemap": [matching_epm],
                                "epoch_clock": device_entry.get("epoch_clock", []),
                                "t0_t1": device_entry.get("t0_t1", []),
                                "underlying_epochs": {
                                    "underlying": daqsys,
                                    "epoch_id": device_entry.get("epoch_id", ""),
                                    "epoch_session_id": device_entry.get("epoch_session_id", ""),
                                    "epochprobemap": epochprobemaps,
                                    "epoch_clock": device_entry.get("epoch_clock", []),
                                    "t0_t1": device_entry.get("t0_t1", []),
                                },
                            }
                        )

            result[probe.id] = et

        return result

    def __repr__(self) -> str:
        """String representation."""
        return f"ndi_probe({self._name}|{self._reference}|{self._type})"


def _epm_field(epm: Any, field: str) -> Any:
    """Read a field from an epochprobemap object or dict (None if absent)."""
    if isinstance(epm, dict):
        return epm.get(field, None)
    return getattr(epm, field, None)


# =========================================================================
# ndi_probe Type Map utilities
# =========================================================================

_PROBE_TYPE_MAP: dict[str, str] | None = None


def initProbeTypeMap() -> dict[str, str]:
    """Load the probe type→class mapping from ``probetype2object.json``.

    MATLAB equivalent: ndi.probe.fun.initProbeTypeMap

    Reads the JSON file that maps probe type strings (e.g. ``'n-trode'``)
    to class names (e.g. ``'ndi.probe.timeseries.mfdaq'``).

    Returns:
        Dict mapping type strings to class name strings.
    """
    import json

    try:
        from ..common import ndi_common_PathConstants

        json_path = ndi_common_PathConstants.COMMON_FOLDER / "probe" / "probetype2object.json"
    except Exception:
        return {}

    if not json_path.exists():
        return {}

    with open(json_path) as f:
        entries = json.load(f)

    result: dict[str, str] = {}
    for entry in entries:
        if isinstance(entry, dict) and "type" in entry and "classname" in entry:
            result[entry["type"]] = entry["classname"]

    return result


def getProbeTypeMap() -> dict[str, str]:
    """Return the cached probe type→class mapping.

    MATLAB equivalent: ndi.probe.fun.getProbeTypeMap

    Loads the mapping on first call, then returns the cached version.

    Returns:
        Dict mapping probe type strings to class name strings.
    """
    global _PROBE_TYPE_MAP
    if _PROBE_TYPE_MAP is None:
        _PROBE_TYPE_MAP = initProbeTypeMap()
    return _PROBE_TYPE_MAP
