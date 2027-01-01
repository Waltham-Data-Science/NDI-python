"""
ndi.epoch.epochset - Abstract base class for epoch management.

This module provides the ndi_epoch_epochset abstract base class that defines
the interface for objects that manage epochs (recording periods).
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Annotated, Any

import numpy as np
import pydantic
from pydantic import Field

from ..time import ndi_time_clocktype
from ..time.timemapping import ndi_time_timemapping


class ndi_epoch_epochset(ABC):
    """
    Abstract base class for epoch management.

    ndi_epoch_epochset defines the interface for objects that manage epochs,
    providing methods for accessing epoch tables, clock types, and
    time ranges.

    Subclasses must implement:
        - buildepochtable(): Construct the epoch table
        - epochsetname(): Return the name of this epoch set
        - issyncgraphroot(): Control graph traversal behavior

    The epoch table is cached with a hash value to avoid recomputation.

    Attributes:
        _epochtable_cache: Cached epoch table
        _epochtable_hash: Hash of cached epoch table

    Example:
        >>> class MyEpochSet(ndi_epoch_epochset):
        ...     def buildepochtable(self):
        ...         return [{'epoch_number': 1, 'epoch_id': 'ep1', ...}]
        ...     def epochsetname(self):
        ...         return 'my_epochset'
        ...     def issyncgraphroot(self):
        ...         return True
    """

    def __init__(self):
        """Initialize epoch set with empty cache."""
        self._epochtable_cache: list[dict[str, Any]] | None = None
        self._epochtable_hash: str | None = None
        self._epochgraph_cache: (
            tuple[np.ndarray, list[list[ndi_time_timemapping | None]]] | None
        ) = None
        self._epochgraph_cache_hash: str | None = None

    @abstractmethod
    def buildepochtable(self) -> list[dict[str, Any]]:
        """
        Build the epoch table for this epoch set.

        This method constructs the epoch table structure containing
        all epochs managed by this object.

        Returns:
            List of epoch entries, each with fields:
            - epoch_number: Integer position (1-indexed)
            - epoch_id: Unique identifier string
            - epoch_session_id: ndi_session containing this epoch
            - epochprobemap: List of ndi_epoch_epochprobemap objects
            - epoch_clock: List of ndi_time_clocktype objects
            - t0_t1: List of (t0, t1) tuples per clock
            - underlying_epochs: Dict with underlying epoch info
        """
        pass

    @abstractmethod
    def epochsetname(self) -> str:
        """
        Return the name of this epoch set.

        Returns:
            Human-readable name for this epoch set
        """
        pass

    @abstractmethod
    def issyncgraphroot(self) -> bool:
        """
        Check if this epoch set is a sync graph root.

        Root epoch sets terminate graph traversal. Non-root epoch
        sets (like probes) continue traversal to underlying elements.

        Returns:
            True if this is a root (stop traversal),
            False to continue traversal
        """
        pass

    def epochtable(
        self,
        force_rebuild: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """
        Get the epoch table with caching.

        Returns the cached epoch table if valid, otherwise rebuilds
        it using buildepochtable().

        Args:
            force_rebuild: If True, ignore cache and rebuild

        Returns:
            Tuple of (epoch_table, hash_value)
        """
        if force_rebuild or self._epochtable_cache is None:
            self._epochtable_cache = self.buildepochtable()
            self._epochtable_hash = self._compute_hash(self._epochtable_cache)

        return self._epochtable_cache, self._epochtable_hash

    def _compute_hash(self, epochtable: list[dict[str, Any]]) -> str:
        """Compute hash of epoch table for cache validation."""

        # Create a stable string representation.  Objects with to_dict()
        # (like ndi_epoch_epoch) already exclude circular back-references,
        # so we prefer that.  For anything else, fall back to repr()
        # rather than blindly walking __dict__, which can hit cycles
        # (e.g. epoch -> epochset_object -> epoch table -> epoch).
        def make_hashable(obj):
            if isinstance(obj, dict):
                return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, (list, tuple)):
                return tuple(make_hashable(x) for x in obj)
            elif isinstance(obj, np.ndarray):
                return tuple(obj.flatten().tolist())
            elif hasattr(obj, "to_dict"):
                return make_hashable(obj.to_dict())
            else:
                return obj

        hashable = make_hashable(epochtable)
        hash_str = hashlib.md5(str(hashable).encode()).hexdigest()
        return hash_str

    def numepochs(self) -> int:
        """
        Return the number of epochs.

        Returns:
            Number of epochs in the epoch table
        """
        et, _ = self.epochtable()
        return len(et)

    @pydantic.validate_call
    def epochclock(self, epoch_number: Annotated[int, Field(ge=1)]) -> list[ndi_time_clocktype]:
        """
        Get clock types for an epoch.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            List of ndi_time_clocktype objects for this epoch

        Raises:
            IndexError: If epoch_number is out of range
        """
        et, _ = self.epochtable()
        if epoch_number > len(et):
            raise IndexError(f"ndi_epoch_epoch {epoch_number} out of range (1..{len(et)})")

        entry = et[epoch_number - 1]
        return entry.get("epoch_clock", [])

    @pydantic.validate_call
    def t0_t1(self, epoch_number: Annotated[int, Field(ge=1)]) -> list[tuple[float, float]]:
        """
        Get time range for an epoch.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            List of (t0, t1) tuples, one per clock type

        Raises:
            IndexError: If epoch_number is out of range
        """
        et, _ = self.epochtable()
        if epoch_number > len(et):
            raise IndexError(f"ndi_epoch_epoch {epoch_number} out of range (1..{len(et)})")

        entry = et[epoch_number - 1]
        return entry.get("t0_t1", [(np.nan, np.nan)])

    @pydantic.validate_call
    def epochid(self, epoch_number: Annotated[int, Field(ge=1)]) -> str:
        """
        Get epoch ID for an epoch number.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            ndi_epoch_epoch identifier string

        Raises:
            IndexError: If epoch_number is out of range
        """
        et, _ = self.epochtable()
        if epoch_number > len(et):
            raise IndexError(f"ndi_epoch_epoch {epoch_number} out of range (1..{len(et)})")

        return et[epoch_number - 1].get("epoch_id", "")

    @pydantic.validate_call
    def epochnumber(self, epoch_id: str) -> int:
        """
        Get epoch number for an epoch ID.

        Args:
            epoch_id: ndi_epoch_epoch identifier string

        Returns:
            ndi_epoch_epoch number (1-indexed)

        Raises:
            ValueError: If epoch_id not found
        """
        et, _ = self.epochtable()
        for i, entry in enumerate(et):
            if entry.get("epoch_id") == epoch_id:
                return i + 1

        raise ValueError(f"ndi_epoch_epoch ID not found: {epoch_id}")

    @pydantic.validate_call
    def matchedepochtable(self, hashvalue: str) -> bool:
        """Check whether the cached epoch table's hash matches ``hashvalue``.

        MATLAB equivalent: ``ndi.epoch.epochset.matchedepochtable`` — a
        cache-validity predicate used by ``cached_epochgraph`` to detect a
        stale epoch graph. Returns False when nothing has been cached yet.
        """
        if self._epochtable_cache is None:
            return False
        return self._epochtable_hash == hashvalue

    @pydantic.validate_call
    def epochtableentry(self, epoch_number: Annotated[int, Field(ge=1)]) -> dict[str, Any]:
        """
        Get a single epoch table entry.

        Args:
            epoch_number: ndi_epoch_epoch number (1-indexed)

        Returns:
            ndi_epoch_epoch table entry dict

        Raises:
            IndexError: If epoch_number is out of range
        """
        et, _ = self.epochtable()
        if epoch_number > len(et):
            raise IndexError(f"ndi_epoch_epoch {epoch_number} out of range (1..{len(et)})")

        return et[epoch_number - 1]

    def epochnodes(self) -> list[dict[str, Any]]:
        """Return one epoch node per (epoch, clocktype) pair.

        MATLAB equivalent: ``ndi.epoch.epochset.epochnodes``. An epoch node
        carries the same fields as an epoch table entry (minus
        ``epoch_number``) but pinned to a single ``epoch_clock`` and its
        matching ``t0_t1`` pair, with ``objectname``/``objectclass``
        identifying the owning epoch set. Subclasses (``ndi.daq.system``,
        ``ndi.file.navigator``) may override with a specialised builder;
        this abstract-class version is what ``buildepochgraph`` consumes.
        """
        return epochnodes_of(self)

    def underlyingepochnodes(
        self, epochnode: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], np.ndarray, list[list[ndi_time_timemapping | None]]]:
        """Find the epoch nodes underneath an epoch node, down to the roots.

        MATLAB equivalent: ``ndi.epoch.epochset.underlyingepochnodes``.

        Follows the underlying epochs of ``epochnode``, a node of this object,
        until it gets to an object whose ``issyncgraphroot`` is True (or to a
        DAQ system, which always is a root). Only the underlying epochs with
        the clock of ``epochnode`` are followed. An epoch in ``utc`` also gets
        a node in ``dev_local_time``, which starts at 0.

        Returns:
            Tuple of (unodes, cost, mapping). ``unodes[0]`` is ``epochnode``
            itself. ``cost[i, j]`` is the cost of converting from node i to
            node j (inf if there is no direct conversion), and
            ``mapping[i][j]`` the conversion.
        """
        trivial = ndi_time_timemapping([1.0, 0.0])
        unodes = [epochnode]
        cost = np.ones((1, 1))
        mapping: list[list[ndi_time_timemapping | None]] = [[trivial]]

        def append(node: dict[str, Any], to_it: ndi_time_timemapping, back: ndi_time_timemapping):
            """Add a node that is connected to the first one."""
            nonlocal cost
            n = len(unodes)
            unodes.append(node)
            cost = np.pad(cost, (0, 1), constant_values=np.inf)
            cost[0, n] = cost[n, 0] = cost[n, n] = 1.0
            for row in mapping:
                row.append(None)
            mapping.append([None] * n + [trivial])
            mapping[0][n], mapping[n][0] = to_it, back

        clock = epochnode["epoch_clock"]
        if clock == ndi_time_clocktype.UTC:
            t0, t1 = epochnode["t0_t1"]
            append(
                {
                    **epochnode,
                    "epoch_clock": ndi_time_clocktype.DEV_LOCAL_TIME,
                    "t0_t1": (0.0, t1 - t0),
                },
                ndi_time_timemapping([1.0, -t0]),
                ndi_time_timemapping([1.0, t0]),
            )

        if self.issyncgraphroot():
            return unodes, cost, mapping

        underlying_epochs = epochnode.get("underlying_epochs") or []
        if isinstance(underlying_epochs, dict):  # Python keeps one, not an array of them
            underlying_epochs = [underlying_epochs]

        for ue in underlying_epochs:
            underlying = ue.get("underlying")
            if underlying is None:
                continue
            for k, ue_clock in enumerate(ue.get("epoch_clock") or []):
                if ue_clock != clock:
                    continue
                record = {
                    "epoch_id": ue.get("epoch_id", ""),
                    "epoch_session_id": ue.get("epoch_session_id", ""),
                    "epochprobemap": ue.get("epochprobemap"),
                    "epoch_clock": ue_clock,
                    "t0_t1": ue["t0_t1"][k],
                    "underlying_epochs": None,
                    "objectname": objectname_of(underlying),
                    "objectclass": objectclass_of(underlying),
                }
                # the same epoch, as the underlying object itself describes it
                own = next(
                    (
                        n
                        for n in epochnodes_of(underlying)
                        if n["epoch_id"] == record["epoch_id"] and n["epoch_clock"] == clock
                    ),
                    None,
                )
                n0 = len(unodes)
                append(own or record, trivial, trivial)
                if own is None or not hasattr(underlying, "underlyingepochnodes"):
                    continue
                if underlying.issyncgraphroot():
                    continue

                # deeper; the first node of these is the one just added
                deep_nodes, deep_cost, deep_mapping = underlying.underlyingepochnodes(own)
                m = len(deep_nodes) - 1
                deep_cost = deep_cost + cost[n0, n0]
                cost = np.pad(cost, (0, m), constant_values=np.inf)
                cost[n0:, n0:] = deep_cost
                for row in mapping:
                    row.extend([None] * m)
                mapping.extend([None] * (n0 + 1 + m) for _ in range(m))
                for i, row in enumerate(deep_mapping):
                    mapping[n0 + i][n0:] = row
                unodes.extend(deep_nodes[1:])

        return unodes, cost, mapping

    def epochgraph(
        self,
    ) -> tuple[np.ndarray, list[list[ndi_time_timemapping | None]]]:
        """Return the (cost, mapping) graph over this object's epoch nodes.

        MATLAB equivalent: ``ndi.epoch.epochset.epochgraph``. ``cost`` is an
        MxM matrix (M = number of epoch nodes) where ``cost[i, j]`` is the
        cost of mapping from node i's (epoch, clocktype) to node j's, and
        ``mapping[i][j]`` is the ``ndi_time_timemapping`` that performs the
        conversion (or None where no edge exists). Result is cached and
        invalidated by ``resetepochtable`` or by a changed epoch-table hash.
        """
        _, current_hash = self.epochtable()
        if self._epochgraph_cache is not None and self._epochgraph_cache_hash == current_hash:
            return self._epochgraph_cache

        self._epochgraph_cache = self.buildepochgraph()
        self._epochgraph_cache_hash = current_hash
        return self._epochgraph_cache

    def buildepochgraph(
        self,
    ) -> tuple[np.ndarray, list[list[ndi_time_timemapping | None]]]:
        """Compute the epoch graph from scratch.

        MATLAB equivalent: ``ndi.epoch.epochset.buildepochgraph``. Links
        nodes sharing (epoch_id, epoch_session_id) with the linear rescaling
        implied by their ``t0_t1`` ranges, and delegates cross-clock edges
        to ``ndi_time_clocktype.epochgraph_edge``. Subclasses that know
        richer inter-epoch relationships (e.g. ``ndi.daq.system``) may
        override, typically by calling ``super().buildepochgraph()`` first
        and layering additional edges on the returned matrices.
        """
        return epochgraph_of(self.epochnodes())

    def resetepochtable(self) -> None:
        """Reset (clear) the epoch table and epoch graph caches.

        MATLAB equivalent: ndi.epoch.epochset.resetepochtable
        """
        self._epochtable_cache = None
        self._epochtable_hash = None
        self._epochgraph_cache = None
        self._epochgraph_cache_hash = None


# ---------------------------------------------------------------------------
# The nodes and the graph of any object that has an epoch table. In MATLAB
# ndi.daq.system is an ndi.epoch.epochset; here it is not, and its epochnodes()
# returns text for comparison with MATLAB, so ndi.time.syncgraph uses these.
# ---------------------------------------------------------------------------


def objectname_of(obj: Any) -> str:
    """The name of OBJ in its epoch nodes."""
    if hasattr(obj, "epochsetname"):
        return obj.epochsetname() if callable(obj.epochsetname) else obj.epochsetname
    return getattr(obj, "name", None) or str(obj)


def objectclass_of(obj: Any) -> str:
    """The class of OBJ in its epoch nodes."""
    return getattr(obj, "NDI_DAQSYSTEM_CLASS", None) or type(obj).__name__


def epochnodes_of(obj: Any) -> list[dict[str, Any]]:
    """One epoch node per (epoch, clocktype) pair of the epoch table of OBJ."""
    et = obj.epochtable()
    if isinstance(et, tuple):  # an epochset also returns a hash
        et = et[0]
    objectname, objectclass = objectname_of(obj), objectclass_of(obj)
    nodes: list[dict[str, Any]] = []
    for entry in et or []:
        t0t1_list = entry.get("t0_t1", [])
        for i, clock in enumerate(entry.get("epoch_clock", [])):
            node = {k: v for k, v in entry.items() if k != "epoch_number"}
            node["epoch_clock"] = clock
            node["t0_t1"] = t0t1_list[i] if i < len(t0t1_list) else (np.nan, np.nan)
            node["objectname"] = objectname
            node["objectclass"] = objectclass
            nodes.append(node)
    return nodes


def epochgraph_of(
    nodes: list[dict[str, Any]],
) -> tuple[np.ndarray, list[list[ndi_time_timemapping | None]]]:
    """The (cost, mapping) graph over the epoch nodes of one object."""
    n = len(nodes)
    cost = np.full((n, n), np.inf)
    mapping: list[list[ndi_time_timemapping | None]] = [[None] * n for _ in range(n)]

    trivial = ndi_time_timemapping([1.0, 0.0])

    for i in range(n):
        for j in range(n):
            if i == j:
                cost[i, j] = 1.0
                mapping[i][j] = trivial
                continue

            ni, nj = nodes[i], nodes[j]
            same_epoch = ni.get("epoch_id") == nj.get("epoch_id") and ni.get(
                "epoch_session_id"
            ) == nj.get("epoch_session_id")
            if same_epoch:
                ti0, ti1 = ni["t0_t1"]
                tj0, tj1 = nj["t0_t1"]
                di = ti1 - ti0
                if di == 0:
                    continue
                m = (tj1 - tj0) / di
                b = tj0 - m * ti0
                cost[i, j] = 1.0
                mapping[i][j] = ndi_time_timemapping([m, b])
            else:
                c, mp = ni["epoch_clock"].epochgraph_edge(nj["epoch_clock"])
                if not np.isinf(c):
                    cost[i, j] = c
                    mapping[i][j] = mp

    return cost, mapping
