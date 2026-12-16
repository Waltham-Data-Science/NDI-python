"""
ndi.daq.system.image - image-series DAQ system.

Addresses acquisition systems that produce image-series data: frames on a
pixel grid (2-photon / widefield movies, z-stacks, histology or slide scans).
It is the imaging peer of :class:`ndi.daq.system_mfdaq.ndi_daq_system_mfdaq`.

Unlike mfdaq, an image DAQ system reads FRAMES rather than
(sample x channel) columns. The frame API is delegated to the reader, which
must be an :class:`ndi.daq.reader.image.ndi_daq_reader_image`.

Clock model: a clockless slide scan or z-stack is one epoch with clock
``no_time`` and frames addressed by index; a movie is one epoch with a real
clock (``dev_local_time``) whose per-frame times come from
:meth:`frametimes`.

MATLAB equivalent: src/ndi/+ndi/+daq/+system/image.m
"""

from __future__ import annotations

from typing import Any

from .reader.image import ndi_daq_reader_image
from .system import ndi_daq_system

__all__ = ["ndi_daq_system_image"]


class ndi_daq_system_image(ndi_daq_system):
    """DAQ system for image-series acquisition."""

    NDI_DAQSYSTEM_CLASS = "ndi.daq.system.image"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._ndi_daqsystem_class = self.NDI_DAQSYSTEM_CLASS

        reader = getattr(self, "daqreader", None)
        if reader is not None and not isinstance(reader, ndi_daq_reader_image):
            raise TypeError(
                "The daqreader for an ndi_daq_system_image must be a type of "
                f"ndi.daq.reader.image; got {type(reader).__name__}."
            )

    def _epochfiles(self, epoch: Any) -> list[str]:
        """Files making up an epoch (a 1-based number or an epoch id)."""
        # getepochfiles returns (files, epoch_id); only the files are wanted.
        epochfiles, _ = self.filenavigator.getepochfiles(epoch)
        return epochfiles

    # --- frame API, delegated to the reader -------------------------------
    #
    # As in MATLAB, each of these asks the reader for the live files, or for
    # its ``*_ingested`` variant when the epoch has been ingested (the frames
    # then come from a daqreader_image_epochdata_ingested document, which is
    # how a dataset downloaded from NDI Cloud holds them).
    #
    # Frame indices, select_c and select_z are 0-based (see
    # ndi.daq.reader.image).

    def numframes(self, epoch: Any) -> int:
        """Number of frames (timepoints) in an image epoch."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.numframes_ingested(epochfiles, self.session)
        return self.daqreader.numframes(epochfiles)

    def framesize(self, epoch: Any) -> list[int]:
        """``[Y X C Z T]`` extent of an image epoch, without reading pixels."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.framesize_ingested(epochfiles, self.session)
        return self.daqreader.framesize(epochfiles)

    def dimensionorder(self, epoch: Any) -> str:
        """Dimension order of the frames returned for an epoch."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.dimensionorder_ingested(epochfiles, self.session)
        return self.daqreader.dimensionorder(epochfiles)

    def datatype(self, epoch: Any) -> str:
        """Underlying numeric type of the image data for an epoch."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.datatype_ingested(epochfiles, self.session)
        return self.daqreader.datatype(epochfiles)

    def frametimes(self, epoch: Any, frameind: list[int] | None = None) -> Any:
        """Per-frame times for an epoch, in epoch-clock units."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.frametimes_ingested(epochfiles, frameind, self.session)
        return self.daqreader.frametimes(epochfiles, frameind)

    def readframes(
        self,
        epoch: Any,
        frameind: list[int] | None = None,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> Any:
        """Read image frames for an epoch, in ``YXCZT`` order."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.readframes_ingested(
                epochfiles, frameind, self.session, select_c=select_c, select_z=select_z
            )
        return self.daqreader.readframes(epochfiles, frameind, select_c=select_c, select_z=select_z)

    def metadata(self, epoch: Any) -> dict[str, Any]:
        """Standardized image-acquisition metadata for an epoch, times in seconds."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.metadata_ingested(epochfiles, self.session)
        return self.daqreader.metadata(epochfiles)

    # --- epochset overrides -----------------------------------------------

    def epochclock(self, epoch: Any) -> Any:
        """Clock types for an epoch: ``no_time`` for a stack, a real clock for a movie."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.epochclock_ingested(epochfiles, self.session)
        return self.daqreader.epochclock(epochfiles)

    def t0_t1(self, epoch: Any) -> Any:
        """``[t0 t1]`` begin/end times for an epoch."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.t0_t1_ingested(epochfiles, self.session)
        return self.daqreader.t0_t1(epochfiles)

    def getchannelsepoch(self, epoch: Any) -> list[dict[str, Any]]:
        """Image channels available for one epoch."""
        epochfiles = self._epochfiles(epoch)
        if self._is_ingested(epochfiles):
            return self.daqreader.getchannelsepoch_ingested(epochfiles, self.session)
        return self.daqreader.getchannelsepoch(epochfiles)

    def getchannels(self) -> list[dict[str, Any]]:
        """Image channels available across every epoch, de-duplicated."""
        channels: list[dict[str, Any]] = []
        seen: set[tuple] = set()
        for n in range(1, self.numepochs() + 1):  # epochs are counted from 1
            for ch in self.getchannelsepoch(n):
                key = (ch.get("name"), ch.get("type"), ch.get("time_channel"))
                if key not in seen:
                    seen.add(key)
                    channels.append(ch)
        return channels
