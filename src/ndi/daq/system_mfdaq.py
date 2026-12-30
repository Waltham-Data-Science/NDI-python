"""
ndi.daq.system_mfdaq - Multi-function DAQ system class.

Extends ndi_daq_system with multi-function DAQ specific behavior including
support for various channel types and time/sample conversions.

MATLAB equivalent: src/ndi/+ndi/+daq/+system/mfdaq.m
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..time import DEV_LOCAL_TIME, ndi_time_clocktype
from .mfdaq import ndi_daq_reader_mfdaq, standardize_channel_type
from .system import ndi_daq_system


class ndi_daq_system_mfdaq(ndi_daq_system):
    """
    Multi-function DAQ system.

    Extends ndi_daq_system for multi-function data acquisition systems
    that support various channel types (analog, digital, time,
    auxiliary, event, marker).

    The MFDAQ system delegates data reading to its ndi_daq_reader_mfdaq and
    provides time/sample conversion methods.

    Example:
        >>> sys = ndi_daq_system_mfdaq('intan1', navigator, reader)
        >>> channels = sys.getchannelsepoch(1)
        >>> data = sys.readchannels_epochsamples('ai', [1, 2], 1, 0, 1000)
    """

    NDI_DAQSYSTEM_CLASS = "ndi.daq.system.mfdaq"

    CHANNEL_TYPES = {
        "analog_in": "ai",
        "analog_out": "ao",
        "digital_in": "di",
        "digital_out": "do",
        "auxiliary_in": "ax",
        "time": "t",
        "event": "e",
        "marker": "mk",
    }

    def _getepochfiles(self, epoch_number: int) -> list[str]:
        """Get epoch files, unpacking the tuple from getepochfiles."""
        result = self._filenavigator.getepochfiles(epoch_number)
        return result[0] if isinstance(result, tuple) else result

    def epochclock(self, epoch_number: int) -> list[ndi_time_clocktype]:
        """
        Return clock types for an epoch.

        Delegates to the DAQ reader if available, as t0_t1 does: a reader
        whose files have a global clock too returns more than DEV_LOCAL_TIME.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            List of clock types
        """
        if self._daqreader is not None and self._filenavigator is not None:
            return self._daqreader.epochclock(self._getepochfiles(epoch_number))
        return [DEV_LOCAL_TIME]

    def t0_t1(self, epoch_number: int) -> list[tuple[float, float]]:
        """
        Return start/end times for an epoch.

        Delegates to the DAQ reader if available.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            List of (t0, t1) tuples per clock type
        """
        if self._daqreader is not None and self._filenavigator is not None:
            epochfiles = self._getepochfiles(epoch_number)
            return self._daqreader.t0_t1(epochfiles)
        return [(np.nan, np.nan)]

    def getchannelsepoch(self, epoch_number: int) -> list[Any]:
        """
        Get available channels for an epoch.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            List of ChannelInfo objects
        """
        if self._daqreader is None or self._filenavigator is None:
            return []

        epochfiles = self._getepochfiles(epoch_number)

        if isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            return self._daqreader.getchannelsepoch(epochfiles)
        return []

    def getchannels(self) -> list[Any]:
        """
        Get all available channels across all epochs.

        Returns:
            List of unique ChannelInfo objects
        """
        et = self.epochtable()
        all_channels = []
        seen = set()

        for entry in et:
            epoch_num = entry["epoch_number"]
            channels = self.getchannelsepoch(epoch_num)
            for ch in channels:
                key = (ch.name, ch.type)
                if key not in seen:
                    seen.add(key)
                    all_channels.append(ch)

        return all_channels

    def readchannels_epochsamples(
        self,
        channeltype: str | list[str],
        channel: int | list[int],
        epoch_number: int,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        """
        Read channel data by sample indices.

        Note:
            Unlike MATLAB (1-based), Python sample indices are 0-based:
            sample 0 is the epoch's first sample, as for
            :meth:`epochtimes2samples` and :meth:`epochsamples2times`. A raw
            reader's ``readchannels_epochsamples`` takes 1-based samples, so
            they are converted here; an ingested epoch's reader takes 0-based
            samples already. Both paths read the same samples.

        Args:
            channeltype: Channel type(s) (e.g., 'ai', 'analog_in')
            channel: Channel number(s) (1-indexed)
            epoch_number: ndi_epoch_epoch number (1-indexed)
            s0: Start sample (0-based)
            s1: End sample (0-based)

        Returns:
            Array with shape (num_samples, num_channels)
        """
        if self._daqreader is None or self._filenavigator is None:
            raise RuntimeError("No DAQ reader or file navigator configured")

        epochfiles = self._getepochfiles(epoch_number)
        if not isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            raise TypeError("DAQ reader is not an ndi_daq_reader_mfdaq")

        if self._is_ingested(epochfiles):
            return self._daqreader.readchannels_epochsamples_ingested(
                channeltype, channel, epochfiles, s0, s1, self.session
            )
        # the raw reader's samples are 1-based
        return self._daqreader.readchannels_epochsamples(
            channeltype, channel, epochfiles, s0 + 1, s1 + 1
        )

    def readevents(
        self,
        channeltype: str | list[str],
        channel: int | list[int],
        timeref_or_epoch: Any,
        t0: float,
        t1: float,
    ) -> tuple:
        """
        Read events or markers of specified channels.

        MATLAB equivalent: ndi.daq.system.mfdaq/readevents

        [TIMESTAMPS, DATA] = READEVENTS(MYDEV, CHANNELTYPE, CHANNEL,
        TIMEREF_OR_EPOCH, T0, T1)

        TIMEREF_OR_EPOCH is either an ndi.time.timereference object
        indicating the clock for T0, T1, or an epoch (number or id), which
        indicates the data are to be read from that epoch. As in MATLAB, a
        timereference is not handled yet and raises.

        Args:
            channeltype: Event channel type(s) ('event', 'marker', 'dep', ...)
            channel: Channel number(s)
            timeref_or_epoch: An epoch number (1-indexed) or epoch id, or a
                timereference (not supported)
            t0: Start time
            t1: End time

        Returns:
            Tuple of (timestamps, data)
        """
        from ..time import ndi_time_timereference

        if isinstance(timeref_or_epoch, ndi_time_timereference):
            raise NotImplementedError("this function does not handle working with clocks yet.")
        return self.readevents_epochsamples(channeltype, channel, timeref_or_epoch, t0, t1)

    def readevents_epochsamples(
        self,
        channeltype: str | list[str],
        channel: int | list[int],
        epoch_number: int,
        t0: float,
        t1: float,
    ) -> tuple:
        """
        Read event data for an epoch.

        Args:
            channeltype: Event channel type(s)
            channel: Channel number(s)
            epoch_number: ndi_epoch_epoch number (1-indexed)
            t0: Start time
            t1: End time

        Returns:
            Tuple of (timestamps, data)
        """
        if self._daqreader is None or self._filenavigator is None:
            raise RuntimeError("No DAQ reader or file navigator configured")

        epochfiles = self._getepochfiles(epoch_number)
        if not isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            raise TypeError("DAQ reader is not an ndi_daq_reader_mfdaq")

        if self._is_ingested(epochfiles):
            return self._daqreader.readevents_epochsamples_ingested(
                channeltype, channel, epochfiles, t0, t1, self.session
            )
        return self._daqreader.readevents_epochsamples(channeltype, channel, epochfiles, t0, t1)

    def samplerate(
        self,
        epoch_number: int,
        channeltype: str | list[str],
        channel: int | list[int],
    ) -> np.ndarray:
        """
        Get sample rate for channels in an epoch.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)
            channeltype: Channel type(s)
            channel: Channel number(s)

        Returns:
            Array of sample rates
        """
        if self._daqreader is None or self._filenavigator is None:
            raise RuntimeError("No DAQ reader or file navigator configured")

        epochfiles = self._getepochfiles(epoch_number)
        if not isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            raise TypeError("DAQ reader is not an ndi_daq_reader_mfdaq")

        if self._is_ingested(epochfiles):
            return self._daqreader.samplerate_ingested(
                epochfiles, channeltype, channel, self.session
            )
        return self._daqreader.samplerate(epochfiles, channeltype, channel)

    def epochsamples2times(
        self,
        channeltype: str | list[str],
        channel: int | list[int],
        epoch_number: int,
        samples: np.ndarray,
    ) -> np.ndarray:
        """
        Convert 0-based sample indices to time.

        Note:
            Unlike MATLAB (1-based), Python sample indices are 0-based.
            Sample 0 corresponds to time t0 of the epoch.

        Args:
            channeltype: Channel type(s)
            channel: Channel number(s)
            epoch_number: ndi_epoch_epoch number (1-indexed)
            samples: Sample indices (0-based)

        Returns:
            Time values
        """
        if self._daqreader is None or self._filenavigator is None:
            raise RuntimeError("No DAQ reader or file navigator configured")

        epochfiles = self._getepochfiles(epoch_number)
        if not isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            raise TypeError("DAQ reader is not an ndi_daq_reader_mfdaq")

        if self._is_ingested(epochfiles):
            return self._daqreader.epochsamples2times_ingested(
                channeltype, channel, epochfiles, samples, self.session
            )
        return self._daqreader.epochsamples2times(channeltype, channel, epochfiles, samples)

    def epochtimes2samples(
        self,
        channeltype: str | list[str],
        channel: int | list[int],
        epoch_number: int,
        times: np.ndarray,
    ) -> np.ndarray:
        """
        Convert time to 0-based sample indices.

        Note:
            Unlike MATLAB (1-based), Python sample indices are 0-based.
            Sample 0 corresponds to time t0 of the epoch.

        Args:
            channeltype: Channel type(s)
            channel: Channel number(s)
            epoch_number: ndi_epoch_epoch number (1-indexed)
            times: Time values

        Returns:
            Sample indices (0-based)
        """
        if self._daqreader is None or self._filenavigator is None:
            raise RuntimeError("No DAQ reader or file navigator configured")

        epochfiles = self._getepochfiles(epoch_number)
        if not isinstance(self._daqreader, ndi_daq_reader_mfdaq):
            raise TypeError("DAQ reader is not an ndi_daq_reader_mfdaq")

        if self._is_ingested(epochfiles):
            return self._daqreader.epochtimes2samples_ingested(
                channeltype, channel, epochfiles, times, self.session
            )
        return self._daqreader.epochtimes2samples(channeltype, channel, epochfiles, times)

    @staticmethod
    def mfdaq_channeltypes() -> list[str]:
        """Get list of supported MFDAQ channel types."""
        return [
            "analog_in",
            "analog_out",
            "digital_in",
            "digital_out",
            "time",
            "auxiliary_in",
            "event",
            "marker",
        ]

    @staticmethod
    def mfdaq_prefix(channeltype: str) -> str:
        """
        Get the standard prefix for a channel type.

        Args:
            channeltype: Full channel type name

        Returns:
            Abbreviated prefix (e.g., 'ai' for 'analog_in')
        """
        prefixes = {
            "analog_in": "ai",
            "analog_out": "ao",
            "digital_in": "di",
            "digital_out": "do",
            "auxiliary_in": "ax",
            "time": "t",
            "event": "e",
            "marker": "mk",
        }
        return prefixes.get(standardize_channel_type(channeltype), channeltype)

    @staticmethod
    def mfdaq_type(channeltype: str) -> str:
        """
        Get the preferred full type name for a channel type.

        Args:
            channeltype: Channel type string or abbreviation

        Returns:
            Full standardized channel type name
        """
        return standardize_channel_type(channeltype)
