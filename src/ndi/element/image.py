"""
ndi.element.image - an image-series element.

``ndi_element_image`` is the imaging counterpart of ``ndi_element_timeseries``.
In this version it is supported 'direct' only: built on an
:class:`ndi.probe.image.ndi_probe_image`, it forwards every read to that
probe, whose frames live in the DAQ system's files or in the ingested
image-epoch documents.

Python-specific Notes:
    Frame indices are 0-based and arrays are ``(Y, X, C, Z, T)``, as for
    ``ndi_probe_image``. ``select_c`` / ``select_z`` stand for MATLAB's
    ``'SelectC'`` / ``'SelectZ'`` options.

MATLAB equivalent: src/ndi/+ndi/+element/image.m
"""

from __future__ import annotations

import math
from typing import Any

from . import ndi_element

__all__ = ["ndi_element_image"]


class ndi_element_image(ndi_element):
    """An image-series element ('direct' on an imaging probe)."""

    def ndi_element_class(self) -> str:
        """Return ``'ndi.element.image'``."""
        return "ndi.element.image"

    def _probe(self, what: str) -> Any:
        """The underlying imaging probe, or an error naming what was asked."""
        if not self.direct or self.underlying_element is None:
            raise NotImplementedError(
                f"{what} from a non-direct ndi.element.image is not supported in v1. "
                "Create the element 'direct' on an ndi.probe.image, whose data live in the "
                "ingested image-epoch documents."
            )
        return self.underlying_element

    def readframes(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Read image frames; see ``ndi_probe_image.readframes``."""
        return self._probe("Reading frames").readframes(
            timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z
        )

    def readimages(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Alias for :meth:`readframes`."""
        return self.readframes(timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z)

    def readtimeseries(
        self,
        timeref_or_epoch: Any,
        t0: float = -math.inf,
        t1: float = math.inf,
        select_c: list[int] | None = None,
        select_z: list[int] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Read the image series as a time series."""
        return self._probe("Reading").readtimeseries(
            timeref_or_epoch, t0, t1, select_c=select_c, select_z=select_z
        )

    def samplerate(self, epoch: Any) -> float:
        """-1: frames are not regularly sampled."""
        return self._probe("The sample rate").samplerate(epoch)

    def times2samples(self, epoch: Any, times: Any) -> Any:
        """The frame nearest each time (0-based)."""
        return self._probe("Converting times").times2samples(epoch, times)

    def samples2times(self, epoch: Any, samples: Any) -> Any:
        """The time of each frame index (0-based)."""
        return self._probe("Converting samples").samples2times(epoch, samples)

    def imagemetadata(self, epoch: Any) -> dict[str, Any]:
        """Standardized image-acquisition metadata for an epoch."""
        return self._probe("Image metadata").imagemetadata(epoch)

    def linetimes(self, timeref_or_epoch: Any, t0: float = -math.inf, t1: float = math.inf) -> Any:
        """The time each scanned line of each frame began."""
        return self._probe("Line times").linetimes(timeref_or_epoch, t0, t1)

    def pixeltimes(self, timeref_or_epoch: Any, t0: float = -math.inf, t1: float = math.inf) -> Any:
        """The time each pixel of each frame was sampled."""
        return self._probe("Pixel times").pixeltimes(timeref_or_epoch, t0, t1)
