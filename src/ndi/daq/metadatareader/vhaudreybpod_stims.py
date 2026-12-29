"""
ndi.daq.metadatareader.VHAudreyBPod - VH Lab Audrey BPod stimulus metadata reader.

Reads stimulus parameters from BPod behavioral task summary log JSON files
used in the VH Lab taste experiments.

MATLAB equivalent: src/ndi/+ndi/+daq/+metadatareader/VHAudreyBPod.m
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import validate_call

from ..metadatareader import ndi_daq_metadatareader


class ndi_daq_metadatareader_VHAudreyBPod(ndi_daq_metadatareader):
    """
    Metadata reader for VH Lab Audrey BPod stimulus systems.

    Reads stimulus parameters from JSON summary log files produced by
    BPod behavioral task systems.

    Example:
        >>> reader = ndi_daq_metadatareader_VHAudreyBPod()
        >>> params = reader.readmetadata(['triggers.tsv', 'summary_log.json'])
    """

    SUMMARY_FILE_PATTERN = r"_summary_log\.json$"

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
        Read stimulus metadata from BPod summary log files.

        Args:
            epochfiles: List of file paths for the epoch

        Returns:
            List of parameter dictionaries
        """
        # With a file pattern, the matching file is read, as in MATLAB, and an
        # error in it is raised.
        if self._files_matching_pattern(epochfiles):
            return super().readmetadata(epochfiles)

        # Look for summary_log.json
        summary_file = self._find_summary_file(epochfiles)
        if summary_file is None:
            return []

        return self._read_summary_json(summary_file)

    def _find_summary_file(self, epochfiles: list[str]) -> str | None:
        """Find the BPod summary log JSON file in epoch files."""
        pattern = re.compile(self.SUMMARY_FILE_PATTERN, re.IGNORECASE)
        for f in epochfiles:
            if pattern.search(f):
                return f
        return None

    def readmetadatafromfile(self, filepath: str) -> list[dict[str, Any]]:
        """
        Read metadata from a BPod summary log JSON file.

        Args:
            filepath: Path to the JSON file

        Returns:
            List of 7 parameter dicts; see :meth:`readAudreyBPodJson`
        """
        with open(filepath, encoding="utf-8") as f:
            return self.readAudreyBPodJson(json.load(f))

    @staticmethod
    @validate_call
    def readAudreyBPodJson(S: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Convert a VHAudreyBPod structure to stimulus parameters.

        Args:
            S: The contents of the JSON file

        Returns:
            One parameter dict per stimulus: entries 1-6 are solenoids 1-6
            and entry 7 is the wash (water) stimulus

        Raises:
            KeyError: If ``S`` lacks an expected field
        """
        common = {
            "DelayBeforeNextStim": S["DelayB4NextStim"],
            "WashDuration": S["WashDuration"],
            "InterStimulusTime": S["InterStimTime"],
        }
        parameters = []
        for k in range(1, 7):
            tastant = S[f"Sol{k}_Tastant"]
            parameters.append(
                {
                    "stimid": k,
                    "isUsed": S[f"Sol{k}"],
                    "solenoidValve": S[f"Sol{k}Valve"],
                    "tastant": tastant,
                    "solenoidOpenDuration": S[f"Stim{k}OpenDuration"],
                    **common,
                    "isblank": int(isinstance(tastant, str) and tastant.lower() == "water"),
                }
            )
        parameters.append(
            {
                "stimid": 7,
                "isUsed": 1,  # always used
                "solenoidValve": S["WaterSolenoidNum"],
                "tastant": "Water",
                "solenoidOpenDuration": S["WashDuration"],
                **common,
                "isblank": 0,
            }
        )
        return parameters

    def _read_summary_json(self, filepath: str) -> list[dict[str, Any]]:
        """:meth:`readmetadatafromfile`, but empty for a missing file."""
        if not Path(filepath).is_file():
            return []
        return self.readmetadatafromfile(filepath)

    def __repr__(self) -> str:
        return f"ndi_daq_metadatareader_VHAudreyBPod(id='{self.id[:8]}...')"
