"""ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr

VH lab visual stimulus reader for epochs without a Spike2 data file.

This reader is the same as
:class:`~ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2.ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2`
except that it does not need the Spike2 data file (``spike2data.smr``) of the
epoch. It is for older experiments where the Spike2 file was not kept (or is
an empty stub) but the text files that the Spike2 script wrote
(``stimtimes.txt``) and the stimulus record (``stims.mat``) exist.

The only information the parent class takes from the Spike2 file is the
duration of the recording. Here, the epoch begins at time 0 and ends at the
latest time found in ``stimtimes.txt`` (stimulus and frame times, and the time
that the last stimulus was cleared according to ``stims.mat``) and in
``twophotontimes.txt``, if that file is in the epoch directory.

It is the stimulus reader of the ``fitzpatricklab`` DAQ systems
(``ndi_common/daq_systems/fitzpatricklab/vhvis_spike2.json``), so a session
imported from that era -- for example the two-photon dataset of Li et al.
2008 -- names this class in its DAQ reader document and cannot be opened
without it.

MATLAB equivalent:
``+ndi/+setup/+daq/+reader/+mfdaq/+stimulus/vhlabvisspike2nosmr.m``
"""

from __future__ import annotations

import os

import numpy as np

from .vhlabvisspike2 import (
    _field,
    _mti_list,
    ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2,
)

__all__ = ["ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr"]


class ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr(
    ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2
):
    """VH lab visual stimulus reader that does not open ``spike2data.smr``."""

    NDI_DAQREADER_CLASS = "ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr"

    def t0_t1(self, epochfiles) -> list[tuple[float, float]]:
        """Return the beginning and end times of an epoch.

        Returns ``[(0, t1)]``, where ``t1`` is the latest time in the text
        records of the epoch (see the module documentation). The Spike2 data
        file is not read.

        MATLAB equivalent: vhlabvisspike2nosmr/t0_t1.
        """
        from vhlib.StimDecode import getstimscript, read_stimtimes_txt

        pathname = os.path.dirname(epochfiles[0])
        _stimid, stimtimes, frametimes = read_stimtimes_txt(pathname)
        stimtimes = np.asarray(stimtimes, dtype=float).ravel()
        t1 = max([0.0, *stimtimes.tolist()])
        for ft in frametimes:
            ft = np.asarray(ft, dtype=float).ravel()
            if ft.size:
                t1 = max(t1, float(ft.max()))
        try:
            _ss, mti = getstimscript(pathname)
            mti = _mti_list(mti)
            if mti and len(mti) == len(stimtimes):
                sst = np.asarray(_field(mti[-1], "startStopTimes"), dtype=float).ravel()
                timeshift = stimtimes[-1] - sst[1]
                t1 = max(t1, float(sst[3] + timeshift))
        except Exception:  # noqa: BLE001 - as MATLAB's bare catch
            # the stimulus record is not needed to find the duration
            pass
        twophotonfile = os.path.join(pathname, "twophotontimes.txt")
        if os.path.isfile(twophotonfile):
            tp = np.loadtxt(twophotonfile, ndmin=1, dtype=float).ravel()
            if tp.size:
                t1 = max(t1, float(tp.max()))
        return [(0.0, float(t1))]

    def __repr__(self) -> str:
        return f"ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr(id='{self.id}')"
