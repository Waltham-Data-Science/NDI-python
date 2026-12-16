"""
ndi.probe.image - an imaging probe backed by an ndi.daq.system.image.

``ndi_probe_image`` is the imaging counterpart of the ``ndi_probe_timeseries``
/ ``ndi_probe_timeseries_mfdaq`` pair. It reads image frames from the
``ndi_daq_system_image`` that acquired them and returns each frame's time in
the units of the epoch clock, mirroring how a time-series probe returns sample
times for electrophysiology.

Clock model:

* A movie (2-photon, widefield) is an epoch with a real clock
  (``dev_local_time``); frames are selected by time, and the returned ``t``
  holds each frame's time.
* A clockless stack (z-stack, slide scan) is an epoch with clock ``no_time``;
  ``t0`` / ``t1`` are then frame indices and ``t`` holds frame indices.

Frames are not regularly sampled, so :meth:`samplerate` returns -1 and
:meth:`times2samples` / :meth:`samples2times` map through the frame times
instead of assuming a constant rate.

Python-specific Notes:
    Frame indices ("samples") are 0-based, like every other sample index in
    NDI-python, where MATLAB's are 1-based. Arrays are ``(Y, X, C, Z, T)``.
    ``select_c`` / ``select_z`` are 0-based and stand for MATLAB's
    ``'SelectC'`` / ``'SelectZ'`` options.

MATLAB equivalent: src/ndi/+ndi/+probe/image.m
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..time.clocktype import ndi_time_clocktype
from ..time.timereference import ndi_time_timereference
from . import ndi_probe

__all__ = ["ndi_probe_image"]


def _is_no_time(clock: Any) -> bool:
    """Is CLOCK the 'no_time' clock type (given as an enum or a string)?"""
    return getattr(clock, "value", clock) == ndi_time_clocktype.NO_TIME.value


class ndi_probe_image(ndi_probe):
    """An imaging probe: frames on a pixel grid, each with a time."""

    def ndi_element_class(self) -> str:
        """Return ``'ndi.probe.image'``."""
        return "ndi.probe.image"

    # ------------------------------------------------------------------
    # the DAQ system and device epoch behind one of this probe's epochs
    # ------------------------------------------------------------------

    def _epoch_entry(self, epoch: int | str) -> dict[str, Any]:
        """The epoch table entry for an epoch number (from 1) or epoch id."""
        et, _ = self.epochtable()
        if isinstance(epoch, (int, np.integer)) and not isinstance(epoch, bool):
            if 1 <= int(epoch) <= len(et):
                return et[int(epoch) - 1]
            raise IndexError(f"Epoch {epoch} out of range (1..{len(et)}).")
        for entry in et:
            if entry.get("epoch_id") == epoch:
                return entry
        raise ValueError(f"No such epoch: {epoch!r}.")

    def imageepochinfo(
        self, epoch: int | str, with_frametimes: bool = False
    ) -> tuple[Any, Any, bool, np.ndarray | None]:
        """The image DAQ system, device epoch and clock kind of an epoch.

        Returns ``(dsys, devepoch, isclockless, ft)``: the
        ``ndi_daq_system_image`` behind the epoch, that system's epoch id,
        whether the epoch has clock ``no_time``, and -- only if
        ``with_frametimes`` -- the time of every frame of the epoch.

        MATLAB equivalent: ndi.probe.image/imageepochinfo (protected).
        """
        from ..daq.system_image import ndi_daq_system_image

        underlying = self._epoch_entry(epoch).get("underlying_epochs", {})
        dsys = underlying.get("underlying")
        devepoch = underlying.get("epoch_id")
        if not isinstance(dsys, ndi_daq_system_image):
            raise TypeError("ndi.probe.image must be backed by an ndi.daq.system.image.")
        ec = dsys.epochclock(devepoch)
        isclockless = bool(ec) and _is_no_time(ec[0])
        ft = None
        if with_frametimes:
            ft = np.asarray(dsys.frametimes(devepoch), dtype=float).reshape(-1)
        return dsys, devepoch, isclockless, ft

    def epochid(self, epoch: int | str) -> str:  # type: ignore[override]
        """The epoch id for an epoch number (from 1); an id is returned as it is."""
        if isinstance(epoch, str):
            return epoch
        return super().epochid(int(epoch))

    # ------------------------------------------------------------------
    # reading frames
    # ------------------------------------------------------------------

    def readframesepoch(
        self,
        epoch: int | str,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ndi_time_timereference]:
        """Read image frames from a single epoch.

        Reads the frames of ``epoch`` (an epoch number from 1, or an epoch
        id) whose times fall in ``[t0, t1]``, given in the epoch clock.

        Returns ``(images, t, timeref)``: ``images`` in ``YXCZT`` order,
        ``t`` the time of each returned frame, and ``timeref`` an
        ndi_time_timereference describing ``t``.

        For a clockless epoch (clock ``no_time``, e.g. a z-stack or slide
        scan) there are no times; ``t0`` and ``t1`` are then FRAME INDICES
        (0-based, inclusive) and ``t`` holds the frame indices.

        MATLAB equivalent: ndi.probe.image/readframesepoch.
        """
        dsys, devepoch, isclockless, ft = self.imageepochinfo(epoch, with_frametimes=True)
        eid = self.epochid(epoch)
        ec = dsys.epochclock(devepoch)
        n = int(dsys.numframes(devepoch))

        if isclockless:
            lo = 0 if not math.isfinite(t0) else max(0, math.ceil(t0))
            hi = n - 1 if not math.isfinite(t1) else min(n - 1, math.floor(t1))
            frameind = np.arange(lo, hi + 1)
            t = frameind.astype(float)
            clock = ndi_time_clocktype.NO_TIME
        else:
            frameind = np.flatnonzero((ft >= t0) & (ft <= t1))
            t = ft[frameind]
            clock = ec[0] if isinstance(ec[0], ndi_time_clocktype) else ndi_time_clocktype(ec[0])

        images = dsys.readframes(
            devepoch, [int(i) for i in frameind], select_c=select_c, select_z=select_z
        )
        timeref = ndi_time_timereference(self, clock, eid, 0)
        return images, t, timeref

    def readframes(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ndi_time_timereference]:
        """Read image frames from an imaging probe.

        ``timeref_or_epoch`` is either an epoch (a number from 1 or an epoch
        id), in which case ``t0`` / ``t1`` are in that epoch's clock, or an
        ndi_time_timereference, in which case ``t0`` / ``t1`` are in its
        units and are converted through the session's syncgraph; the read
        may then span several epochs.

        Returns ``(images, t, timeref)``; see :meth:`readframesepoch`.

        MATLAB equivalent: ndi.probe.image/readframes.
        """
        if not isinstance(timeref_or_epoch, ndi_time_timereference):
            return self.readframesepoch(
                timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z
            )

        from ..epoch.functions import epochrange

        timeref = timeref_or_epoch
        dlt = ndi_time_clocktype.DEV_LOCAL_TIME
        syncgraph = self.session.syncgraph
        epoch_t0_out, epoch0_timeref, msg = syncgraph.time_convert(timeref, t0, self, dlt)
        epoch_t1_out, epoch1_timeref, msg1 = syncgraph.time_convert(timeref, t1, self, dlt)
        if epoch0_timeref is None or epoch1_timeref is None:
            raise ValueError(
                f"Could not find time mapping (maybe wrong epoch name?): {msg or msg1}"
            )

        er, _, gt0_t1 = epochrange(
            epoch0_timeref.referent, dlt, epoch0_timeref.epoch, epoch1_timeref.epoch
        )
        images_parts: list[np.ndarray] = []
        t_parts: list[np.ndarray] = []
        for i, epoch_here in enumerate(er):
            if i == 0:
                start = epoch_t0_out
            else:
                start = gt0_t1[i][0]
                start = -math.inf if math.isnan(start) else start
            if i == len(er) - 1:
                stop = epoch_t1_out
            else:
                stop = gt0_t1[i][1]
                stop = math.inf if math.isnan(stop) else stop
            images_here, t_here, _ = self.readframesepoch(
                epoch_here, start, stop, select_c=select_c, select_z=select_z
            )
            t_here = np.asarray(t_here, dtype=float).reshape(-1)
            images_parts.append(images_here)
            if t_here.size and not np.any(np.isnan(t_here)):
                here_ref = ndi_time_timereference(
                    epoch0_timeref.referent,
                    epoch0_timeref.clocktype,
                    epoch_here,
                    epoch0_timeref.time,
                )
                t_here = np.asarray(
                    [
                        syncgraph.time_convert(
                            here_ref, float(v), timeref.referent, timeref.clocktype
                        )[0]
                        for v in t_here
                    ],
                    dtype=float,
                )
            t_parts.append(t_here)
        images = np.concatenate(images_parts, axis=4) if images_parts else np.zeros((0,) * 5)
        t = np.concatenate(t_parts) if t_parts else np.zeros(0)
        return images, t, timeref

    def readimages(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ndi_time_timereference]:
        """Alias for :meth:`readframes`.

        MATLAB equivalent: ndi.probe.image/readimages.
        """
        return self.readframes(timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z)

    def numframes(self, epoch: int | str) -> int:
        """Number of frames in an epoch.

        MATLAB equivalent: ndi.probe.image/numframes.
        """
        dsys, devepoch, _, _ = self.imageepochinfo(epoch)
        return int(dsys.numframes(devepoch))

    def framesize(self, epoch: int | str) -> list[int]:
        """``[Y X C Z T]`` extent of an epoch.

        MATLAB equivalent: ndi.probe.image/framesize.
        """
        dsys, devepoch, _, _ = self.imageepochinfo(epoch)
        return [int(v) for v in dsys.framesize(devepoch)]

    # ------------------------------------------------------------------
    # the time-series interface (ndi.time.timeseries in MATLAB)
    # ------------------------------------------------------------------

    def readtimeseries(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ndi_time_timereference]:
        """Read the image series as a time series.

        The same as :meth:`readframes`, except that an epoch with clock
        ``no_time`` is refused: it has no time <-> frame mapping.

        MATLAB equivalent: ndi.probe.image/readtimeseries.
        """
        if isinstance(timeref_or_epoch, ndi_time_timereference):
            return self.readframes(timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z)
        return self.readtimeseriesepoch(
            timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z
        )

    def readtimeseriesepoch(
        self,
        epoch: int | str,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, ndi_time_timereference]:
        """Read one epoch of the image series as a time series.

        MATLAB equivalent: ndi.probe.image/readtimeseriesepoch.
        """
        _, _, isclockless, _ = self.imageepochinfo(epoch)
        if isclockless:
            raise ValueError(
                f"Epoch '{self.epochid(epoch)}' has clock 'no_time'; it has no time <-> frame "
                "mapping and cannot be read as a time series. Use readframes(epoch, i0, i1) "
                "with frame indices instead."
            )
        return self.readframesepoch(epoch, t0, t1, select_c=select_c, select_z=select_z)

    def samplerate(self, epoch: int | str) -> float:
        """-1: frames are not regularly sampled.

        MATLAB equivalent: ndi.probe.image/samplerate.
        """
        return -1.0

    def _frametimes_or_refuse(self, epoch: int | str) -> np.ndarray:
        _, _, isclockless, ft = self.imageepochinfo(epoch, with_frametimes=True)
        if isclockless:
            raise ValueError(
                f"Epoch '{self.epochid(epoch)}' has clock 'no_time'; frames are addressed "
                "by index, not time."
            )
        return ft

    def times2samples(self, epoch: int | str, times: Any) -> np.ndarray:
        """The frame nearest each time (0-based frame indices).

        ``-inf`` gives the first frame (0) and ``+inf`` the last.

        MATLAB equivalent: ndi.probe.image/times2samples (1-based there).
        """
        ft = self._frametimes_or_refuse(epoch)
        times = np.asarray(times, dtype=float)
        samples = np.zeros(times.shape, dtype=int)
        flat_t, flat_s = times.reshape(-1), samples.reshape(-1)
        for i, v in enumerate(flat_t):
            if math.isinf(v):
                flat_s[i] = 0 if v < 0 else ft.size - 1
            else:
                flat_s[i] = int(np.argmin(np.abs(ft - v)))
        return samples

    def samples2times(self, epoch: int | str, samples: Any) -> np.ndarray:
        """The time of each frame index (0-based); NaN for an index out of range.

        MATLAB equivalent: ndi.probe.image/samples2times (1-based there).
        """
        ft = self._frametimes_or_refuse(epoch)
        samples = np.asarray(samples)
        times = np.full(samples.shape, np.nan)
        valid = (samples >= 0) & (samples < ft.size)
        times[valid] = ft[samples[valid].astype(int)]
        return times

    # ------------------------------------------------------------------
    # acquisition metadata and per-line / per-pixel timing
    # ------------------------------------------------------------------

    def imagemetadata(self, epoch: int | str) -> dict[str, Any]:
        """Standardized image-acquisition metadata for an epoch (times in seconds).

        MATLAB equivalent: ndi.probe.image/imagemetadata.
        """
        dsys, devepoch, _, _ = self.imageepochinfo(epoch)
        return dsys.metadata(devepoch)

    def frameselect(
        self, timeref_or_epoch: Any, t0: float = -math.inf, t1: float = math.inf
    ) -> tuple[np.ndarray, Any, int, int]:
        """The frame times in a window, with the epoch and the frame's Y and X extent.

        Returns ``(t, epoch, Y, X)``. Used by :meth:`linetimes` and
        :meth:`pixeltimes`.

        MATLAB equivalent: ndi.probe.image/frameselect (protected).
        """
        if not isinstance(timeref_or_epoch, ndi_time_timereference):
            epoch = timeref_or_epoch
            dsys, devepoch, isclockless, ft = self.imageepochinfo(epoch, with_frametimes=True)
            if isclockless:
                raise ValueError(
                    f"Epoch '{self.epochid(epoch)}' has clock 'no_time'; it has no frame times."
                )
            t = ft[(ft >= t0) & (ft <= t1)]
        else:
            timeref = timeref_or_epoch
            dlt = ndi_time_clocktype.DEV_LOCAL_TIME
            syncgraph = self.session.syncgraph
            t0c, e0, _ = syncgraph.time_convert(timeref, t0, self, dlt)
            t1c, e1, _ = syncgraph.time_convert(timeref, t1, self, dlt)
            if e0 is None or e1 is None:
                raise ValueError("Could not find a time mapping (maybe a wrong epoch name?).")
            if e0.epoch != e1.epoch:
                raise ValueError(
                    "linetimes/pixeltimes support a single epoch per call; the requested "
                    "[t0,t1] spans more than one epoch. Call per epoch."
                )
            epoch = e0.epoch
            dsys, devepoch, isclockless, ft = self.imageepochinfo(epoch, with_frametimes=True)
            if isclockless:
                raise ValueError(
                    f"Epoch '{self.epochid(epoch)}' has clock 'no_time'; it has no frame times."
                )
            ftsel = ft[(ft >= t0c) & (ft <= t1c)]
            here_ref = ndi_time_timereference(self, dlt, e0.epoch, 0)
            t = np.asarray(
                [
                    syncgraph.time_convert(here_ref, float(v), timeref.referent, timeref.clocktype)[
                        0
                    ]
                    for v in ftsel
                ],
                dtype=float,
            )
        sz = dsys.framesize(devepoch)
        return t, epoch, int(sz[0]), int(sz[1])

    def linetimes(
        self, timeref_or_epoch: Any, t0: float = -math.inf, t1: float = math.inf
    ) -> np.ndarray:
        """The time each scanned line of each frame began: ``(Y, Nframes)``.

        Needs raster line timing (``line_period``) in :meth:`imagemetadata`.

        MATLAB equivalent: ndi.probe.image/linetimes.
        """
        t, epoch, Y, _ = self.frameselect(timeref_or_epoch, t0, t1)  # noqa: N806
        m = self.imagemetadata(epoch)
        line_period = _nan_if_none(m.get("line_period"))
        if math.isnan(line_period):
            raise ValueError(
                "No raster line timing (line_period) is available for this epoch, so line "
                "times cannot be computed. Check imagemetadata(epoch)."
            )
        return np.arange(Y)[:, None] * line_period + t[None, :]

    def pixeltimes(
        self, timeref_or_epoch: Any, t0: float = -math.inf, t1: float = math.inf
    ) -> np.ndarray:
        """The time each pixel of each frame was sampled: ``(Y, X, 1, 1, Nframes)``.

        Needs ``line_period`` and ``dwell_time`` in :meth:`imagemetadata`.
        With bidirectional scanning, every second line runs in reverse.

        MATLAB equivalent: ndi.probe.image/pixeltimes.
        """
        t, epoch, Y, X = self.frameselect(timeref_or_epoch, t0, t1)  # noqa: N806
        m = self.imagemetadata(epoch)
        line_period = _nan_if_none(m.get("line_period"))
        dwell_time = _nan_if_none(m.get("dwell_time"))
        if math.isnan(line_period):
            raise ValueError(
                "No raster line timing (line_period) is available for this epoch, so pixel "
                "times cannot be computed. Check imagemetadata(epoch)."
            )
        if math.isnan(dwell_time):
            raise ValueError(
                "No per-pixel dwell_time is available for this epoch; per-pixel times cannot "
                "be computed. Use linetimes for line-level timing."
            )
        lineoff = np.arange(Y)[:, None] * line_period  # (Y, 1)
        off = lineoff + np.arange(X)[None, :] * dwell_time  # (Y, X), forward
        if m.get("bidirectional"):
            rev = np.arange(X - 1, -1, -1)[None, :] * dwell_time
            odd = np.arange(Y) % 2 == 1  # the 2nd, 4th, ... line run in reverse
            off[odd, :] = lineoff[odd] + rev
        return off[:, :, None, None, None] + t[None, None, None, None, :]

    def __repr__(self) -> str:
        return (
            f"ndi_probe_image(name='{self._name}', reference={self._reference}, "
            f"type='{self._type}')"
        )


def _nan_if_none(value: Any) -> float:
    """A metadata value as a float, with a missing one as NaN."""
    return float("nan") if value is None else float(value)
