"""ndi.setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2 — second (projector) vhlab stimulus computer.

In some vhlab experiments a second stimulus computer, running its own copy of
NewStim with its own settings, drives an LCD projector that delivers patterned
light to the cortex (for example, the optogenetic stimulation of ProjectorScope 2
in Wang, Palmigiano, Miller and Van Hooser 2026). RunScriptRemote sends it an
"alternate" stimulus script ('alt_script') with the same number of stimuli in the
same display order as the visual stimulus script, and the projector computer waits
for a trigger from the visual stimulus computer before each stimulus
(NewStimTriggeredStimPresentation). It saves its record as ``stims_alt.mat``
(saveScript, MTI2, start) in the epoch directory, next to the visual stimulus
computer's ``stims.mat``.

The projector computer's clock is not recorded by Spike2. Each projector
stimulus is paired with the visual stimulus with the same index (the counts and
stimulus ids must agree), and the projector computer's clock is mapped to Spike2
time with a straight line (offset and rate) fit to pairs of matching times.

The visual stimulus computer triggers the projector computer at the start of each
visual stimulus's pre-stimulus time (NewStim's 'Stim_BGpre_trigger', which
raises the pre-time line); the projector computer starts its own stimulus, with
its own pre-time ('BGpretime' in its script), when it sees the trigger. So when
the visual computer's ``stims.mat`` is among the epoch files, the pairs are the
start of each projector stimulus (the first of ``startStopTimes``) and the start
of the visual stimulus's pre-time in Spike2 time (its trigger in ``stimtimes.txt``
minus its pre-time). The projector's onsets then keep their real offset from the
visual onsets: in Wang et al. (2026) the projector's pre-time was 0.42 s and the
visual stimulus's 0.5 s, so the light came on about 0.08 s before the grating.
Without ``stims.mat``, the projector onsets are paired with the visual triggers
instead (a warning is given), which puts the light onset on the grating onset.

The fit is robust: pairs more than 0.1 s off the line are left out of it. Each
projector time (onset, offset, setup, clear, frames) is then mapped through the
line, so a projector stimulus that started late (the projector computer did not
always start on its trigger; in 2017-02-17 t00013 the first stimulus started
about 9 s late) is placed where it happened, not on the trigger. The latency from
the trigger to the projector's response (a few ms) is in the fitted offset and is
not measured.

This device produces the following event channels in each epoch:

=============  ==========================================
Channel name   Signal description
=============  ==========================================
mk1            stimulus on/off
mk2            stimid
mk3            stimulus open/close
e1             frame times of the projector
e2             vertical refresh trigger (not recorded; empty)
e3             pretime trigger
=============  ==========================================

MATLAB equivalent:
``+ndi/+setup/+daq/+reader/+mfdaq/+stimulus/vhlabprojectorspike2.m``

Python-specific Notes:
    MATLAB's error and warning identifiers are kept as the ``identifier``
    attribute of :class:`VHLabProjectorSpike2Error` and
    :class:`VHLabProjectorSpike2Warning`. The structure ``ev`` is a dict.
"""

from __future__ import annotations

import os
import re
import warnings
from typing import Annotated, Any

import numpy as np
from pydantic import ConfigDict, Field, FilePath, validate_call

from ndi.daq.mfdaq import standardize_channel_type

from .vhlabvisspike2 import (
    MTI_MAPPING_FILE,
    STIMTIMES_MAPPING_FILE,
    _field,
    _load_mapping,
    _mti_list,
    ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2,
)

__all__ = [
    "VHLabProjectorSpike2Error",
    "VHLabProjectorSpike2Warning",
    "ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2",
]

_IDENTIFIER = "ndi:setup:daq:reader:mfdaq:stimulus:vhlabprojectorspike2:"

#: The number MATLAB's sscanf(line, '%f') reads next, after any white space.
_NUMBER = re.compile(
    r"\s*([+-]?(?:nan|inf(?:inity)?|(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?))", re.IGNORECASE | re.ASCII
)


class VHLabProjectorSpike2Error(ValueError):
    """An epoch's projector record cannot be read or aligned.

    ``identifier`` is the MATLAB error identifier, whose last part is
    ``MissingFiles``, ``CountMismatch``, ``StimulusMismatch`` or
    ``UnknownChannel``.
    """

    def __init__(self, name: str, message: str):
        super().__init__(message)
        self.identifier = _IDENTIFIER + name


class VHLabProjectorSpike2Warning(UserWarning):
    """The projector times of an epoch may be less exact than usual.

    ``identifier`` is the MATLAB warning identifier, whose last part is
    ``NoVisualRecord`` or ``PoorClockFit``.
    """

    def __init__(self, name: str, message: str):
        super().__init__(message)
        self.identifier = _IDENTIFIER + name


def _has_field(record: Any, name: str) -> bool:
    """MATLAB ``isfield`` for a record that ``_field`` reads."""
    if isinstance(record, dict):
        return name in record
    names = getattr(getattr(record, "dtype", None), "names", None)
    if names is not None:
        return name in names
    return hasattr(record, name)


def _load_mti(filename: str) -> list:
    """The MTI2 cell array of a NewStim ``.mat`` record, as a list."""
    from scipy.io import loadmat

    g = loadmat(filename, squeeze_me=True, struct_as_record=False)
    return _mti_list(g["MTI2"])


def _start_stop_times(record: Any) -> np.ndarray:
    return np.asarray(_field(record, "startStopTimes"), dtype=float).ravel()


class ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2(
    ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2
):
    """Device object for a second (projector) vhlab stimulus computer."""

    NDI_DAQREADER_CLASS = "ndi.setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2"

    def readevents_epochsamples_native(self, channeltype, channel, epochfiles, t0, t1):
        """Read events or markers of specified channels for a specified epoch.

        See :meth:`ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2.readevents_epochsamples_native`.
        """
        if isinstance(channel, (int, np.integer)):
            channel = [int(channel)]
        if isinstance(channeltype, str):
            channeltype = [channeltype] * len(channel)
        ev, epoch_name = self.projectorEvents(epochfiles)

        def interleave(on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            times = np.column_stack([on, off]).ravel()
            codes = np.column_stack([np.ones(len(on)), -np.ones(len(off))]).ravel()
            return times, codes

        timestamps: list[np.ndarray] = []
        data: list[np.ndarray] = []
        for ct, ch in zip(channeltype, channel):
            kind = standardize_channel_type(ct)
            if kind == "marker":
                if ch == 1:
                    ts, d = interleave(ev["onset"], ev["offset"])
                elif ch == 2:
                    ts, d = ev["onset"], ev["stimid"]
                elif ch == 3:
                    ts, d = interleave(ev["setup"], ev["clear"])
                else:
                    raise VHLabProjectorSpike2Error(
                        "UnknownChannel", f"Unknown marker channel mk{ch} in epoch {epoch_name}."
                    )
            elif kind == "event":
                if ch == 1:
                    ts = ev["frames"]
                elif ch == 2:
                    ts = np.zeros(0)
                elif ch == 3:
                    ts = ev["setup"]
                else:
                    raise VHLabProjectorSpike2Error(
                        "UnknownChannel", f"Unknown event channel e{ch} in epoch {epoch_name}."
                    )
                d = np.ones(len(ts))
            elif kind in ("metadata", "md"):
                continue  # metadata channels return nothing
            else:
                raise VHLabProjectorSpike2Error("UnknownChannel", f"Unknown channel type {ct}.")
            keep = (ts >= t0) & (ts <= t1)
            timestamps.append(ts[keep])
            data.append(d[keep])

        # if only 1 channel entry to return, make it non-list
        if len(data) == 1:
            return timestamps[0], data[0]
        return timestamps, data

    @staticmethod
    @validate_call
    def projectorEvents(epochfiles: list[str]) -> tuple[dict[str, Any], str]:
        """The times of the projector stimuli of an epoch, in Spike2 time.

        Returns ``(ev, epochName)``. ``ev`` is a dict with the keys ``onset``,
        ``offset``, ``setup``, ``clear`` (one entry per stimulus presentation),
        ``stimid``, ``frames`` (all frame times), ``clockFit`` (the line
        ``[rate, offset]`` from the projector clock to Spike2 time),
        ``residual`` (the visual time minus the fitted projector time of each
        pair; a projector stimulus that started late has a negative residual)
        and ``anchor`` (``"trigger"`` if the pairs are the trigger times,
        ``"onset"`` if they are the onsets; see the module documentation).

        ``epochfiles`` must include ``stimtimes.txt`` and ``stims_alt.mat``; if
        they include the visual computer's ``stims.mat``, the trigger times are
        used.
        """
        cls = ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2
        by_name: dict[str, str] = {}
        for f in epochfiles:
            by_name.setdefault(os.path.basename(f), f)
        if "stims_alt.mat" not in by_name or "stimtimes.txt" not in by_name:
            raise VHLabProjectorSpike2Error(
                "MissingFiles", "The epoch files must include stimtimes.txt and stims_alt.mat."
            )
        pathname = os.path.dirname(by_name["stimtimes.txt"])
        epoch_name = os.path.splitext(os.path.basename(pathname))[0]

        stimid, stimtimes = cls.readStimtimes(by_name["stimtimes.txt"])
        mti = _load_mti(by_name["stims_alt.mat"])
        mappingfile1 = os.path.join(pathname, STIMTIMES_MAPPING_FILE)
        if os.path.isfile(mappingfile1):
            mapping = _load_mapping(mappingfile1)
            stimid = stimid[mapping]
            stimtimes = stimtimes[mapping]
        mti_mapping = None
        mappingfile2 = os.path.join(pathname, MTI_MAPPING_FILE)
        if os.path.isfile(mappingfile2):
            mti_mapping = _load_mapping(mappingfile2)
            mti = [mti[k] for k in mti_mapping]

        # the visual stimulus computer's record, for the start of each pre-time
        vis_mti: list = []
        if "stims.mat" in by_name:
            try:
                vis_mti = _load_mti(by_name["stims.mat"])
            except Exception:  # noqa: BLE001 - as MATLAB's bare catch
                vis_mti = []
            if vis_mti and mti_mapping is not None:
                vis_mti = [vis_mti[k] for k in mti_mapping]

        n = len(mti)
        if n != len(stimtimes):
            raise VHLabProjectorSpike2Error(
                "CountMismatch",
                f"Epoch {epoch_name}: the projector record (stims_alt.mat) has {n} stimulus "
                f"presentations but stimtimes.txt has {len(stimtimes)} triggers.",
            )

        ids = np.full(n, np.nan)
        start_stop = np.full((n, 4), np.nan)
        for i in range(n):
            mti_stimid = float(np.asarray(_field(mti[i], "stimid")).ravel()[0])
            if stimid[i] != np.mod(mti_stimid, 256):
                raise VHLabProjectorSpike2Error(
                    "StimulusMismatch",
                    f"Epoch {epoch_name}: projector stimulus number {i + 1} does not line up "
                    f"with the visual stimulus triggers: Spike2 says {stimid[i]:g} while the "
                    f"projector computer says {mti_stimid:g}.",
                )
            ids[i] = mti_stimid
            start_stop[i] = _start_stop_times(mti[i])[:4]

        if len(vis_mti) == n:
            anchor = "trigger"
            alt_time = start_stop[:, 0]
            pretime = np.zeros(n)
            for i in range(n):
                vis = _start_stop_times(vis_mti[i])
                pretime[i] = vis[1] - vis[0]
            spike2_time = stimtimes - pretime
        else:
            anchor = "onset"
            warnings.warn(
                VHLabProjectorSpike2Warning(
                    "NoVisualRecord",
                    f"Epoch {epoch_name}: no usable stims.mat from the visual stimulus computer; "
                    "the projector onsets are placed on the visual stimulus onsets.",
                ),
                stacklevel=2,
            )
            alt_time = start_stop[:, 1]
            spike2_time = stimtimes
        p, residual = cls.fitClock(alt_time, spike2_time)

        def to_spike2(t: np.ndarray) -> np.ndarray:
            return p[0] * t + p[1]

        frames = [
            to_spike2(np.asarray(_field(m, "frameTimes"), dtype=float).ravel())
            for m in mti
            if _has_field(m, "frameTimes")
        ]
        ev = {
            "stimid": ids,
            "anchor": anchor,
            "residual": residual,
            "clockFit": p,
            "onset": to_spike2(start_stop[:, 1]),
            "offset": to_spike2(start_stop[:, 2]),
            "setup": to_spike2(start_stop[:, 0]),
            "clear": to_spike2(start_stop[:, 3]),
            "frames": np.concatenate(frames) if frames else np.zeros(0),
        }
        return ev, epoch_name

    @staticmethod
    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def fitClock(
        altTimes: np.ndarray | list[float],
        spike2Times: np.ndarray | list[float],
        tolerance: Annotated[float, Field(gt=0)] = 0.1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Robust straight-line map from the projector clock to Spike2 time.

        Returns ``(p, residual)``. Fits ``spike2Times = p[0]*altTimes + p[1]``
        to paired times, leaving out of the fit the pairs that are more than
        ``tolerance`` (default 0.1 s) off the line (e.g., projector stimuli
        that started late). ``residual`` is ``spike2Times`` minus the fitted
        line, for every pair; a projector stimulus that started late has a
        negative residual.
        """
        alt = np.asarray(altTimes, dtype=float).ravel()
        spike2 = np.asarray(spike2Times, dtype=float).ravel()
        n = len(alt)
        if n == 0:
            return np.array([1.0, 0.0]), np.zeros(0)
        if n == 1:
            return np.array([1.0, spike2[0] - alt[0]]), np.zeros(1)

        def median(x: np.ndarray) -> float:
            return float(np.median(x)) if len(x) else np.nan  # as MATLAB's median([])

        # first guess: the median rate over consecutive pairs, robust to a few late stimuli
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = median(np.diff(spike2) / np.diff(alt))
        if not np.isfinite(rate) or rate <= 0:
            rate = 1.0
        offset = median(spike2 - rate * alt)
        keep = np.abs(spike2 - (rate * alt + offset)) <= tolerance
        for _ in range(3):
            if keep.sum() >= 3:
                p = np.polyfit(alt[keep], spike2[keep], 1)
            else:
                p = np.array([rate, median(spike2[keep] - rate * alt[keep])])
            new_keep = np.abs(spike2 - (p[0] * alt + p[1])) <= tolerance
            if np.array_equal(new_keep, keep) or new_keep.sum() < 2:
                break
            keep = new_keep
        residual = spike2 - (p[0] * alt + p[1])
        if keep.sum() < n / 2:
            warnings.warn(
                VHLabProjectorSpike2Warning(
                    "PoorClockFit",
                    f"Only {keep.sum()} of {n} projector stimuli are within {tolerance:g} s of the "
                    "fitted clock; the projector times may be wrong.",
                ),
                stacklevel=2,
            )
        return p, residual

    @staticmethod
    @validate_call
    def readStimtimes(filename: FilePath) -> tuple[np.ndarray, np.ndarray]:
        """Read the stimulus numbers and onsets from a ``stimtimes.txt`` file.

        Each line of a stimtimes.txt file holds a stimulus number, its onset
        in Spike2 time and the times of its frames. Returns ``(stimid,
        stimtimes)``, with one entry per line that has at least 2 numbers.
        """
        stimid = []
        stimtimes = []
        for line in filename.read_text().splitlines():
            first = _NUMBER.match(line)
            second = _NUMBER.match(line, first.end()) if first else None
            if second is None or np.isnan(float(first[1])):
                continue
            stimid.append(float(first[1]))
            stimtimes.append(float(second[1]))
        return np.array(stimid, dtype=float), np.array(stimtimes, dtype=float)

    def __repr__(self) -> str:
        return f"ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2(id={self.id[:8]}...)"
