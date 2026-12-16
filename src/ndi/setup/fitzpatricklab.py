"""ndi.setup.fitzpatricklab - Initialize a session for Van Hooser's Fitzpatrick lab era data.

Python equivalent of MATLAB's ``ndi.setup.fitzpatricklab()``. Thin wrapper
around :func:`ndi.setup.lab` that loads the DAQ systems in
``ndi_common/daq_systems/fitzpatricklab`` and the synchronization rules in
``ndi_common/sync_rules/fitzpatricklab``.

These experiments (two-photon imaging with a PrairieView microscope and
visual stimulation with NewStim and Spike2, 2005-2010) are organized like VH
lab experiments (test directories ``t00001``, ``t00002``, ... with
``reference.txt``, ``stimtimes.txt`` and ``stims.mat``, and the PrairieView
images in ``t00001-001``, ...), with these differences:

- There is no ``verticalblanking.txt`` and ``spike2data.smr`` may be an empty
  stub, so the stimulus system ``vhvis_spike2`` is defined here with only
  ``reference.txt``, ``stimtimes.txt`` and ``stims.mat``, and it uses a reader
  that does not open the Spike2 file
  (``ndi.setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr``).
- The time of each two-photon frame, in the units of the stimulus clock, is
  in ``twophotontimes.txt`` rather than ``frametrigger.txt``. NDI-matlab's
  ``ndi.setup.conv.vhlab.twophoton.writeFrameSyncFiles`` converts it to the
  file ``vhprairieview2vhvis_spike2time.txt`` that the sync rule reads. That
  converter has no Python port.

The DAQ systems keep the names ``vhvis_spike2`` and ``vhprairieview`` because
``ndi.setup.epoch.epochprobemap_daqsystem_vhlab`` refers to these names. For
this reason a session should be set up with either ``ndi.setup.vhlab`` or
``ndi.setup.fitzpatricklab``, never both.

MATLAB equivalent: ``src/ndi/+ndi/+setup/fitzpatricklab.m``

Python-specific Notes:
    As for the other lab wrappers, MATLAB's function creates and returns an
    ndi.session.dir from a reference and a directory; this one takes a
    session the caller already made (see the ``setup`` entry in
    ``src/ndi/ndi_matlab_python_bridge.yaml``).
"""

from __future__ import annotations

from .lab import lab


def fitzpatricklab(session, force_update: bool = False) -> None:
    """Add the Fitzpatrick-lab-era DAQ systems to an NDI session.

    Parameters
    ----------
    session : ndi.session.session_base
        The NDI session to add DAQ systems to.
    force_update : bool
        Remove and re-create the DAQ systems the session already has. Mirrors
        MATLAB's ``'forceUpdate'`` option.
    """
    lab(session, "fitzpatricklab", force_update=force_update)
