"""ndi.setup.daq.reader.mfdaq.stimulus — Stimulus-specific DAQ readers.

Lab-specific DAQ reader variants that handle stimulus presentation
data in addition to standard electrophysiology recordings.

MATLAB equivalent: ``+ndi/+setup/+daq/+reader/+mfdaq/+stimulus/``
"""

from .nielsenvisintan import ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisintan
from .nielsenvisneuropixelsglx import (
    ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisneuropixelsglx,
)
from .vhaudreybpod import ndi_setup_daq_reader_mfdaq_stimulus_VHAudreyBPod
from .vhlabprojectorspike2 import ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2
from .vhlabvisspike2 import ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2
from .vhlabvisspike2nosmr import ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr

__all__ = [
    "ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2",
    "ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr",
    "ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2",
    "ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisintan",
    "ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisneuropixelsglx",
    "ndi_setup_daq_reader_mfdaq_stimulus_VHAudreyBPod",
]
