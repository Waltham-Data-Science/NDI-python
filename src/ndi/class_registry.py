"""Unified NDI class registry for cross-language document compatibility.

Maps NDI class identifier strings (e.g. ``"ndi.probe.timeseries.mfdaq"``)
to their Python implementation classes.  This registry is used in two
directions:

* **Object → ndi_document**: each Python class exposes an ``NDI_*_CLASS``
  constant or ``ndi_element_class()`` method that returns its
  identifier, which gets written into the document.
* **ndi_document → Object**: :func:`get_class` looks up the Python class
  for a given identifier string so the object can be reconstructed.

The identifiers intentionally mirror the MATLAB class hierarchy to
ensure cross-language database compatibility.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

# Lazily populated on first access to avoid circular imports.
_REGISTRY: dict[str, type] | None = None


def _build_registry() -> dict[str, type]:
    """Build the class registry by importing all known NDI classes."""
    from .daq.metadatareader import (
        ndi_daq_metadatareader,
        ndi_daq_metadatareader_NewStimStims,
        ndi_daq_metadatareader_NielsenLabStims,
        ndi_daq_metadatareader_RayoLabStims,
        ndi_daq_metadatareader_VHAudreyBPod,
    )
    from .daq.reader.image.ndr import ndi_daq_reader_image_ndr
    from .daq.reader.mfdaq.blackrock import ndi_daq_reader_mfdaq_blackrock
    from .daq.reader.mfdaq.cedspike2 import ndi_daq_reader_mfdaq_cedspike2
    from .daq.reader.mfdaq.intan import ndi_daq_reader_mfdaq_intan
    from .daq.reader.mfdaq.ndr import ndi_daq_reader_mfdaq_ndr
    from .daq.reader.mfdaq.spikegadgets import ndi_daq_reader_mfdaq_spikegadgets
    from .daq.system import ndi_daq_system
    from .daq.system_image import ndi_daq_system_image
    from .element import ndi_element
    from .element.ensemble import ndi_element_ensemble
    from .element.image import ndi_element_image
    from .element_timeseries import ndi_element_timeseries
    from .epoch.epochprobemap import ndi_epoch_epochprobemap
    from .epoch.epochprobemap_daqsystem import ndi_epoch_epochprobemap__daqsystem
    from .file.navigator import ndi_file_navigator
    from .file.navigator.epochdir import ndi_file_navigator_epochdir
    from .file.navigator.rhd_series import ndi_file_navigator_rhd_series
    from .file.navigator.rhd_series_epochdir import (
        ndi_file_navigator_rhd_series_epochdir,
    )
    from .neuron import ndi_neuron
    from .probe import ndi_probe
    from .probe.image import ndi_probe_image
    from .probe.timeseries import ndi_probe_timeseries
    from .probe.timeseries_mfdaq import ndi_probe_timeseries_mfdaq
    from .probe.timeseries_stimulator import ndi_probe_timeseries_stimulator
    from .setup.daq.reader.mfdaq.stimulus.nielsenvisintan import (
        ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisintan,
    )
    from .setup.daq.reader.mfdaq.stimulus.nielsenvisneuropixelsglx import (
        ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisneuropixelsglx,
    )
    from .setup.daq.reader.mfdaq.stimulus.rayolab_intanseries import (
        ndi_setup_daq_reader_mfdaq_stimulus_rayolab_intanseries,
    )
    from .setup.daq.reader.mfdaq.stimulus.vhaudreybpod import (
        ndi_setup_daq_reader_mfdaq_stimulus_VHAudreyBPod,
    )
    from .setup.daq.reader.mfdaq.stimulus.vhlabprojectorspike2 import (
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2,
    )
    from .setup.daq.reader.mfdaq.stimulus.vhlabvisspike2 import (
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2,
    )
    from .setup.daq.reader.mfdaq.stimulus.vhlabvisspike2nosmr import (
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr,
    )
    from .setup.epoch import ndi_setup_epoch_epochprobemap_daqsystem_vhlab
    from .setup.file.navigator.vhlab_np_imecdir import ndi_setup_file_navigator_vhlab_np_imecdir
    from .setup.file.navigator.vhprairie2p import ndi_setup_file_navigator_vhPrairie2p
    from .util.classname import ndi_matlab_classname

    registry: dict[str, type] = {}

    # Elements / probes (keyed by ndi_element_class() return value)
    #
    # ndi_element_timeseries and ndi_neuron MUST be present or a document whose
    # element.ndi_element_class is "ndi.element.timeseries"/"ndi.neuron" cannot
    # be reconstructed -- MATLAB stores class(obj), so those are exactly the
    # names a MATLAB-written timeseries element or neuron carries, and
    # ndi_session_base._document_to_object raises on a name it cannot resolve
    # (issue #133).
    for cls in (
        ndi_element,
        ndi_element_ensemble,
        ndi_element_image,
        ndi_element_timeseries,
        ndi_neuron,
        ndi_probe,
        ndi_probe_image,
        ndi_probe_timeseries,
        ndi_probe_timeseries_mfdaq,
        ndi_probe_timeseries_stimulator,
    ):
        registry[cls().ndi_element_class()] = cls

    # DAQ readers (keyed by NDI_DAQREADER_CLASS constant)
    for cls in (
        ndi_daq_reader_mfdaq_intan,
        ndi_daq_reader_mfdaq_blackrock,
        ndi_daq_reader_mfdaq_cedspike2,
        ndi_daq_reader_mfdaq_ndr,
        ndi_daq_reader_mfdaq_spikegadgets,
        ndi_daq_reader_image_ndr,
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2,
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabvisspike2nosmr,
        ndi_setup_daq_reader_mfdaq_stimulus_vhlabprojectorspike2,
        ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisintan,
        ndi_setup_daq_reader_mfdaq_stimulus_nielsenvisneuropixelsglx,
        ndi_setup_daq_reader_mfdaq_stimulus_rayolab_intanseries,
        ndi_setup_daq_reader_mfdaq_stimulus_VHAudreyBPod,
    ):
        registry[cls.NDI_DAQREADER_CLASS] = cls

    # DAQ metadata readers (keyed by the name newdocument() writes)
    for cls in (
        ndi_daq_metadatareader,
        ndi_daq_metadatareader_NewStimStims,
        ndi_daq_metadatareader_NielsenLabStims,
        ndi_daq_metadatareader_RayoLabStims,
        ndi_daq_metadatareader_VHAudreyBPod,
    ):
        registry[ndi_matlab_classname(cls.__name__)] = cls

    # Epoch probe maps (named by a file navigator's epochprobemap_class).
    # "ndi.epoch.ndi_epoch_epochprobemap" is the navigator's Python default.
    registry["ndi.epoch.epochprobemap"] = ndi_epoch_epochprobemap
    registry["ndi.epoch.ndi_epoch_epochprobemap"] = ndi_epoch_epochprobemap
    registry["ndi.epoch.epochprobemap_daqsystem"] = ndi_epoch_epochprobemap__daqsystem
    registry[ndi_setup_epoch_epochprobemap_daqsystem_vhlab.NDI_EPOCHPROBEMAP_CLASS] = (
        ndi_setup_epoch_epochprobemap_daqsystem_vhlab
    )

    # DAQ systems
    registry[ndi_daq_system.NDI_DAQSYSTEM_CLASS] = ndi_daq_system
    registry[ndi_daq_system_image.NDI_DAQSYSTEM_CLASS] = ndi_daq_system_image

    # File navigators
    registry[ndi_file_navigator.NDI_FILENAVIGATOR_CLASS] = ndi_file_navigator
    registry[ndi_file_navigator_epochdir.NDI_FILENAVIGATOR_CLASS] = ndi_file_navigator_epochdir
    registry[ndi_file_navigator_rhd_series.NDI_FILENAVIGATOR_CLASS] = ndi_file_navigator_rhd_series
    registry[ndi_file_navigator_rhd_series_epochdir.NDI_FILENAVIGATOR_CLASS] = (
        ndi_file_navigator_rhd_series_epochdir
    )
    registry[ndi_setup_file_navigator_vhPrairie2p.NDI_FILENAVIGATOR_CLASS] = (
        ndi_setup_file_navigator_vhPrairie2p
    )
    registry[ndi_setup_file_navigator_vhlab_np_imecdir.NDI_FILENAVIGATOR_CLASS] = (
        ndi_setup_file_navigator_vhlab_np_imecdir
    )
    # Custom lab-specific navigators mapped to epochdir until dedicated classes exist
    registry["ndi.setup.file.navigator.vhlab_np_epochdir"] = ndi_file_navigator_epochdir

    return registry


def get_class(ndi_class_name: str) -> type | None:
    """Look up the Python class for an NDI class identifier.

    Args:
        ndi_class_name: The NDI class identifier string,
            e.g. ``"ndi.probe.timeseries.mfdaq"`` or
            ``"ndi.daq.reader.mfdaq.intan"``.

    Returns:
        The corresponding Python class, or ``None`` if not found.
    """
    global _REGISTRY  # noqa: PLW0603
    if _REGISTRY is None:
        _REGISTRY = _build_registry()
    return _REGISTRY.get(ndi_class_name)


def get_all() -> dict[str, type]:
    """Return a copy of the full registry (mainly for debugging)."""
    global _REGISTRY  # noqa: PLW0603
    if _REGISTRY is None:
        _REGISTRY = _build_registry()
    return dict(_REGISTRY)
