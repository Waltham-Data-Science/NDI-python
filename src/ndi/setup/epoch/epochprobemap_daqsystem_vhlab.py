"""
ndi.setup.epoch.epochprobemap_daqsystem_vhlab - vhlab epoch probe maps.

Builds epoch probe maps from the small files vhlab writes beside each epoch's
data. The file's name tells its form:

- ``reference.txt``: PrairieView 2-photon imaging (``vhprairieview``)
- ``stimtimes.txt``: the visual stimulus computer (``vhvis_spike2``)
- ``stims_alt.mat``: the projector stimulus computer (``vhprojector_spike2``)
- ``vhtaste_sync.txt``: the taste rig's sync line (``vhtaste_sync``)
- ``*_stimulus_triggers_log.tsv``: BPod stimuli (``vhtaste_bpod``, ``vhajbpod_np``)
- ``VHDEVICE_channelgrouping.txt``: electrodes on ``vhspike2``, ``vhintan``,
  ``vhlv`` or ``vhwillow``

MATLAB equivalent: src/ndi/+ndi/+setup/+epoch/epochprobemap_daqsystem_vhlab.m
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from vlt.string.intseq2str import intseq2str

from ...epoch.epochprobemap_daqsystem import ndi_epoch_epochprobemap__daqsystem
from ...probe import getProbeTypeMap
from ...subject import ndi_subject

__all__ = ["ndi_setup_epoch_epochprobemap_daqsystem_vhlab"]

#: vhlab shorthand in reference.txt -> canonical NDI probe type. The
#: channelgrouping branch does the same thing for singleEC/ntrode -> n-trode.
_PROBE_TYPE_ALIASES = {"prairietp": "two-photon-imaging"}

#: Every reference.txt row describes a probe read out through the image DAQ
#: system's single logical image channel.
_PRAIRIEVIEW_DEVICESTRING = "vhprairieview:image1"

#: The channels of the visual and projector stimulators, one probe map entry each.
_STIMULATOR_CHANNELS = ("mk1", "mk2", "mk3", "e1", "e2", "e3", "md1")

#: The channels of the BPod stimulators.
_BPOD_CHANNELS = ("mk1", "mk2", "mk3", "e1", "e2", "md1")

_TRIGGER_SUFFIX = "_stimulus_triggers_log.tsv"

_CHANNELGROUPING_DEVICES = ("vhspike2", "vhintan", "vhlv", "vhwillow")


class ndi_setup_epoch_epochprobemap_daqsystem_vhlab(ndi_epoch_epochprobemap__daqsystem):
    """Epoch probe map for vhlab DAQ systems."""

    NDI_EPOCHPROBEMAP_CLASS = "ndi.setup.epoch.epochprobemap_daqsystem_vhlab"

    @classmethod
    def from_file(cls, filename: str) -> list[ndi_setup_epoch_epochprobemap_daqsystem_vhlab]:
        """Build the probe maps described by one vhlab epoch file.

        See the module docstring for the files that are understood.

        Raises:
            FileNotFoundError: If there is no ``subject.txt``.
            ValueError: If the subject identifier or the file is not valid.
        """
        basename = os.path.basename(filename)
        subject_id = cls._read_subject_id(filename)
        if basename == "vhtaste_sync.txt":
            return [cls("vhtaste_sync", 1, "event", "vhtaste_sync:dep1", subject_id)]
        if basename == "stimtimes.txt":
            return cls._stimulator("vhvis_spike2", _STIMULATOR_CHANNELS, subject_id)
        if basename == "stims_alt.mat":  # its presence is all that is used
            return cls._stimulator("vhprojector_spike2", _STIMULATOR_CHANNELS, subject_id)
        if basename.endswith(_TRIGGER_SUFFIX):
            # Two rigs write this file: an Intan recording (.rhd) one
            # directory above it means vhtaste_bpod.
            one_up = Path(filename).absolute().parent.parent
            device = "vhtaste_bpod" if any(one_up.glob("*.rhd")) else "vhajbpod_np"
            return cls._stimulator(device, _BPOD_CHANNELS, subject_id)
        if basename == "reference.txt":
            return cls._from_reference_txt(filename, subject_id)
        return cls._from_channelgrouping_txt(filename, subject_id)

    @classmethod
    def _stimulator(
        cls, device: str, channels: tuple[str, ...], subject_id: str
    ) -> list[ndi_setup_epoch_epochprobemap_daqsystem_vhlab]:
        """One stimulator entry for each channel of *device*."""
        return [cls(device, 1, "stimulator", f"{device}:{ch}", subject_id) for ch in channels]

    @classmethod
    def _from_reference_txt(
        cls, filename: str, subject_id: str
    ) -> list[ndi_setup_epoch_epochprobemap_daqsystem_vhlab]:
        """Parse a PrairieView ``reference.txt``.

        The imaging probes are described directly, one per row, as
        ``name<tab>ref<tab>type`` with a header line::

            name    ref     type
            tp      1       prairieTP
        """
        rows = cls._read_table(filename, ["name", "ref", "type"])

        out = []
        for row in rows:
            # reference.txt is often written by hand, so tolerate stray
            # whitespace and any capitalization of the vhlab shorthand.
            ec_type = row["type"].strip()
            ec_type = _PROBE_TYPE_ALIASES.get(ec_type.lower(), ec_type)
            if ec_type not in getProbeTypeMap():
                raise ValueError(f"Unknown probe type {ec_type!r} in reference.txt.")
            out.append(
                cls(
                    name=row["name"].strip(),
                    reference=int(row["ref"]),
                    type=ec_type,
                    devicestring=_PRAIRIEVIEW_DEVICESTRING,
                    subjectstring=subject_id,
                )
            )
        return out

    @classmethod
    def _from_channelgrouping_txt(
        cls, filename: str, subject_id: str
    ) -> list[ndi_setup_epoch_epochprobemap_daqsystem_vhlab]:
        """Parse a ``VHDEVICE_channelgrouping.txt``.

        The table gives the channels of each electrode; the electrode's type
        is in ``reference.txt`` in the same directory::

            name    ref     channel_list
            ctx     1       1 2 3 4
        """
        basename = os.path.basename(filename)
        m = re.search(r"(\w*)_channelgrouping.txt", basename.lower())
        if m is None or "channelgrouping" not in basename:
            raise ValueError(
                f"{basename!r} is not a vhlab epoch probe map file; expected "
                "VHDEVICENAME_channelgrouping.txt. Maybe unintended files in epoch?"
            )
        device = m.group(1)
        if device not in _CHANNELGROUPING_DEVICES:
            raise ValueError(
                f"VHDEVICENAME must be one of {', '.join(_CHANNELGROUPING_DEVICES)}, "
                f"got {device!r}."
            )

        rows = cls._read_table(filename, ["name", "ref", "channel_list"])
        reffile = os.path.join(os.path.dirname(filename), "reference.txt")
        references = cls._read_table(reffile, ["name", "ref", "type"])

        out = []
        for row in rows:
            ec_type = cls._reference_type(row, references, filename)
            if ec_type not in getProbeTypeMap():
                if ec_type.lower() not in ("singleec", "ntrode"):
                    raise ValueError(f"Unknown type {ec_type}.")
                ec_type = "n-trode"
            channels = cls._parse_channel_list(row["channel_list"])
            out.append(
                cls(
                    name=row["name"],
                    reference=int(row["ref"]),
                    type=ec_type,
                    devicestring=f"{device}:ai{intseq2str(channels)}",
                    subjectstring=subject_id,
                )
            )
        return out

    @staticmethod
    def _reference_type(
        row: dict[str, str], references: list[dict[str, str]], filename: str
    ) -> str:
        """The type of a channelgrouping row, from the rows of reference.txt.

        This copies what MATLAB does, which looks like a mistake there: it
        intersects the VALUES of the two match vectors (0 and 1), not the
        positions of the matches, and uses the result as the row number. So
        the type is always that of the first row of reference.txt, and there
        is an error if the name and the reference each match some rows and
        not others, even when exactly one row matches both.
        """
        names = {r["name"] == row["name"] for r in references}
        refs = {int(r["ref"]) == int(row["ref"]) for r in references}
        if names & refs != {True}:
            raise ValueError(
                f"Cannot find exclusive match for name {row['name']} and ref {row['ref']} "
                f"in reference.txt file. Looking in filename {filename}."
            )
        return references[0]["type"]

    @staticmethod
    def _parse_channel_list(text: str) -> list[int]:
        """Read a MATLAB list of channels: ``1 2 3``, ``[1,2,3]`` or ``1:3``."""
        channels: list[int] = []
        for part in re.split(r"[\s,]+", text.strip().strip("[]").strip()):
            m = re.fullmatch(r"(\d+)(?::(\d+))?", part)
            if m is None:
                raise ValueError(f"Cannot read channel_list {text!r}.")
            first = int(m.group(1))
            channels.extend(range(first, int(m.group(2) or first) + 1))
        return channels

    @staticmethod
    def _read_table(filename: str, fields: list[str]) -> list[dict[str, str]]:
        """Read a tab-delimited table, requiring exactly the given fields."""
        with open(filename, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        if not lines:
            raise ValueError(f"{filename} is empty.")

        header = [h.strip() for h in lines[0].split("\t")]
        if header != fields:
            raise ValueError(
                f"{os.path.basename(filename)} fields must be (case-sensitive match): "
                f"{', '.join(fields)}. Got: {header}"
            )

        rows = []
        for ln in lines[1:]:
            parts = [p.strip() for p in ln.split("\t")]
            if len(parts) != len(header):
                raise ValueError(f"Malformed row in {filename}: {ln!r}")
            rows.append(dict(zip(header, parts)))
        return rows

    @staticmethod
    def _read_subject_id(filename: str) -> str:
        """Read ``subject.txt`` from the directory above the epoch directory."""
        epochdir = os.path.dirname(os.path.abspath(filename))
        parentpath = os.path.dirname(epochdir)
        if filename.endswith(_TRIGGER_SUFFIX):  # one directory further up
            parentpath = os.path.dirname(parentpath)
        subjectfile = os.path.join(parentpath, "subject.txt")
        if not os.path.isfile(subjectfile):
            raise FileNotFoundError(f"No subject.txt file found: {subjectfile}.")
        with open(subjectfile, encoding="utf-8") as f:
            subject_id = f.readline().strip()
        ok, msg = ndi_subject.is_valid_local_identifier(subject_id)
        if not ok:
            raise ValueError(f"subject_id string {subject_id} is not a valid subject id: {msg}")
        return subject_id
