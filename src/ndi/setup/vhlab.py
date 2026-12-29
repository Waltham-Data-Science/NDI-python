"""ndi.setup.vhlab - Initialize a session with VHLab DAQ systems.

Python equivalent of MATLAB's ``ndi.setup.vhlab()``. Thin wrapper around
:func:`ndi.setup.lab` that loads the VHLab DAQ system JSON configs from
``ndi_common/daq_systems/vhlab/``.

MATLAB has a named wrapper for each of six labs; only ``rayolab`` had a
Python counterpart, so ``ndi.setup.vhlab(session)`` -- the call every
MATLAB example for this lab uses -- raised AttributeError.

MATLAB equivalent: ``src/ndi/+ndi/+setup/vhlab.m``

As in MATLAB, the session also gets the default filematch sync rule and the
vhlab sync rules from ``ndi_common/sync_rules/vhlab/``. Notes from the
MATLAB file on the newer DAQ systems:

- ``vhneuropixelsGLX_spike2`` is the Neuropixels rig used with the Spike2
  visual stimulus setup. Its SpikeGLX runs keep the probe files in a
  ``*_gN/*_gN_imecN`` subdirectory, which its file navigator
  (``ndi.setup.file.navigator.vhlab_np_imecdir``) requires, so it never claims
  runs of the ``vhneuropixelsGLX`` rig (probe files at the top of ``*_gN``)
  and vice versa. It shares the ``.nidq.meta`` and ``epochprobemap.txt`` files
  with ``vhneuropixelsGLX_nidq``, so the default filematch rule groups their
  epochs.
- ``vhspike2_sync`` is a second logical DAQ system on the Spike2 file of a
  visual stimulus epoch (``t0000N/spike2data.smr``). It has an epoch only
  where the experimenter declares the Spike2 channel that carries the
  irregular (random) sync pulse train in ``t0000N/epochprobemap.txt``, e.g.
  ``sync  1  sync  vhspike2_sync:ai2  <subject>``, so the channel can change
  from day to day without editing any rule. It shares ``reference.txt`` and
  ``spike2data.smr`` with ``vhvis_spike2``, so the default filematch rule puts
  the two on the same clock.
- ``vhneuropixelsGLX_nidq`` and ``vhspike2_sync`` are synchronized by the
  ``ndi.time.syncrule.randomPulses`` rule in
  ``ndi_common/sync_rules/vhlab/vhneuropixelsGLX_nidq2vhspike2_sync.json``:
  the pulse train on NI-DAQ digital line di2 (``'dep2'``; SpikeGLX XD1, as NDR
  numbers the NI-DAQ digital lines from 1) is matched against the pulses on
  the first logical channel of ``vhspike2_sync`` (``'aep_t1.5'``, no channel
  number: the channel named in the epoch's probe map).
- ``vhprojector_spike2`` is a second NewStim computer that drives a projector
  (patterned optogenetic light), triggered by the visual stimulus computer for
  each stimulus. It has an epoch only where its record, ``stims_alt.mat``, is
  in the epoch directory. It shares its other files with ``vhvis_spike2``, so
  the default filematch rule puts the two on the same clock.

Example::

    import ndi
    session = ndi.session.dir("exp001", "/path/to/session")
    ndi.setup.vhlab(session)
"""

from __future__ import annotations

from .lab import lab


def vhlab(session, force_update: bool = False) -> None:
    """Add the VHLab DAQ systems to an NDI session.

    Parameters
    ----------
    session : ndi.session.session_base
        The NDI session to add DAQ systems to.
    force_update : bool
        Remove and re-create the VHLab DAQ systems the session already
        has, rather than leaving them alone -- how a session picks up an
        edited definition. Mirrors MATLAB's ``'forceUpdate'`` option.
    """
    lab(session, "vhlab", force_update=force_update)
