"""
ndi.time.syncgraph - Synchronization graph for time conversion.

This module provides the ndi_time_syncgraph class that manages time synchronization
across epochs and devices using a graph-based approach.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import networkx as nx

    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

from ..epoch.epochset import (
    epochgraph_of,
    epochnodes_of,
    ndi_epoch_epochset,
    objectclass_of,
    objectname_of,
)
from ..epoch.functions import findepochnode
from ..ido import ndi_ido
from ..util.classname import ndi_matlab_classname
from .clocktype import ndi_time_clocktype
from .syncrule_base import ndi_time_syncrule
from .timemapping import ndi_time_timemapping

if TYPE_CHECKING:
    from ..document import ndi_document
    from .timereference import ndi_time_timereference


@dataclass
class ndi_time_epochnode:
    """
    Represents a node in the epoch graph.

    An epoch node represents a specific epoch with its timing information.
    """

    epoch_id: str
    epoch_session_id: str
    epochprobemap: Any  # The probe map for this epoch
    epoch_clock: ndi_time_clocktype
    t0_t1: tuple[float, float]  # Start and end times
    underlying_epochs: dict[str, Any] | None = None
    objectname: str = ""
    objectclass: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "epoch_id": self.epoch_id,
            "epoch_session_id": self.epoch_session_id,
            "epochprobemap": self.epochprobemap,
            "epoch_clock": (
                self.epoch_clock.value
                if isinstance(self.epoch_clock, ndi_time_clocktype)
                else str(self.epoch_clock)
            ),
            "t0_t1": list(self.t0_t1) if self.t0_t1 else None,
            "underlying_epochs": self.underlying_epochs,
            "objectname": self.objectname,
            "objectclass": self.objectclass,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ndi_time_epochnode:
        """Create from dictionary."""
        epoch_clock = data.get("epoch_clock")
        if isinstance(epoch_clock, str):
            epoch_clock = ndi_time_clocktype.from_string(epoch_clock)

        t0_t1 = data.get("t0_t1")
        if isinstance(t0_t1, list):
            t0_t1 = tuple(t0_t1)

        return cls(
            epoch_id=data["epoch_id"],
            epoch_session_id=data["epoch_session_id"],
            epochprobemap=data.get("epochprobemap"),
            epoch_clock=epoch_clock,
            t0_t1=t0_t1,
            underlying_epochs=data.get("underlying_epochs"),
            objectname=data.get("objectname", ""),
            objectclass=data.get("objectclass", ""),
        )


@dataclass
class ndi_time_graphinfo:
    """
    Container for sync graph information.

    Attributes:
        nodes: List of ndi_time_epochnode objects
        G: Adjacency matrix (cost matrix) - G[i,j] is cost from node i to j
        mapping: Matrix of ndi_time_timemapping objects - mapping[i,j] maps time from i to j
        diG: NetworkX DiGraph for path finding
        syncrule_ids: List of sync rule document IDs
        syncrule_G: Matrix indicating which sync rule created each edge
    """

    nodes: list[ndi_time_epochnode] = field(default_factory=list)
    G: np.ndarray | None = None  # Cost matrix
    mapping: list[list[ndi_time_timemapping | None]] | None = None
    diG: Any = None  # NetworkX DiGraph
    syncrule_ids: list[str] = field(default_factory=list)
    syncrule_G: np.ndarray | None = None  # Sync rule index matrix


def _node_dict(node: ndi_time_epochnode) -> dict[str, Any]:
    """The fields of an epoch node as they are; to_dict() turns the clock into text."""
    return dict(vars(node))


def _session_id(session: Any) -> str:
    """The id of a session, or '' without one."""
    ident = getattr(session, "id", "")
    return ident() if callable(ident) else ident


class ndi_time_syncgraph(ndi_ido):
    """
    Synchronization graph for managing time conversion across epochs.

    ndi_time_syncgraph builds a graph where nodes are epochs and edges represent
    time mappings between them. It uses NetworkX to find shortest paths
    for time conversion.

    Example:
        >>> sg = ndi_time_syncgraph(session)
        >>> sg.add_rule(ndi_time_syncrule_filematch())
        >>> t_out, ref_out, msg = sg.time_convert(
        ...     timeref_in, t_in, referent_out, clocktype_out
        ... )
    """

    def __init__(
        self,
        session: Any = None,
        document: ndi_document | None = None,
        identifier: str | None = None,
    ):
        """
        Create a new ndi_time_syncgraph.

        Args:
            session: The NDI session object
            document: Optional document to load from
            identifier: Optional identifier
        """
        if not HAS_NETWORKX:
            raise ImportError(
                "networkx is required for ndi_time_syncgraph. Install with: pip install networkx"
            )

        super().__init__(identifier)

        self._session = session
        self._rules: list[ndi_time_syncrule] = []
        self._cached_ginfo: ndi_time_graphinfo | None = None

        # Load from document if provided
        if document is not None and session is not None:
            self._load_from_document(session, document)

    def _load_from_document(self, session: Any, document: ndi_document) -> None:
        """Load syncgraph state from a document."""
        self._identifier = document.id

        # Load sync rules from document dependencies
        syncrule_ids = document.dependency_value_n("syncrule_id", error_if_not_found=False)
        if syncrule_ids:
            for rule_id in syncrule_ids:
                # Find and load the sync rule document
                from ..query import ndi_query

                q = ndi_query("base.id") == rule_id
                docs = session.database_search(q)
                if docs:
                    rule = ndi_time_syncrule.from_document(session, docs[0])
                    self._rules.append(rule)

    @property
    def session(self) -> Any:
        """Get the session."""
        return self._session

    @property
    def rules(self) -> list[ndi_time_syncrule]:
        """Get the sync rules."""
        return self._rules.copy()

    def add_rule(self, rule: ndi_time_syncrule) -> ndi_time_syncgraph:
        """
        Add a sync rule to the graph.

        Args:
            rule: ndi_time_syncrule to add

        Returns:
            self for chaining
        """
        if not isinstance(rule, ndi_time_syncrule):
            raise TypeError("rule must be a ndi_time_syncrule instance")

        # Check for duplicates
        for existing in self._rules:
            if existing == rule:
                return self

        self._rules.append(rule)
        self._remove_cached_graphinfo()
        return self

    def remove_rule(self, index: int) -> ndi_time_syncgraph:
        """
        Remove a sync rule by index.

        Args:
            index: Index of rule to remove

        Returns:
            self for chaining
        """
        if 0 <= index < len(self._rules):
            del self._rules[index]
            self._remove_cached_graphinfo()
        return self

    def graphinfo(self) -> ndi_time_graphinfo:
        """
        Get the graph information, building if necessary.

        Returns:
            ndi_time_graphinfo object with nodes, cost matrix, mappings, etc.
        """
        if self._cached_ginfo is None:
            self._cached_ginfo = self._build_graphinfo()
        return self._cached_ginfo

    def _build_graphinfo(self) -> ndi_time_graphinfo:
        """
        Build the sync graph from scratch.

        Returns:
            ndi_time_graphinfo with all epoch nodes and mappings
        """
        ginfo = ndi_time_graphinfo()
        ginfo.syncrule_ids = [rule.id for rule in self._rules]

        # Load all DAQ systems from session
        if self._session is None:
            return ginfo

        # Get all DAQ systems
        daqsystems = []
        if hasattr(self._session, "daqsystem_load"):
            daqsystems = self._session.daqsystem_load(name="(.*)")
            if not isinstance(daqsystems, list):
                daqsystems = [daqsystems] if daqsystems else []

        # Add each DAQ system's epochs to the graph
        saved = self.get_ingested() if len(daqsystems) > 1 else []
        for daq in daqsystems:
            ginfo = self._add_epoch(daq, ginfo, daqsystems, saved)

        return ginfo

    def _add_epoch(
        self,
        daqsystem: Any,
        ginfo: ndi_time_graphinfo,
        daqsystems: list[Any] | tuple[Any, ...] = (),
        saved: list[ndi_document] | tuple[ndi_document, ...] = (),
    ) -> ndi_time_graphinfo:
        """
        Add a DAQ system's epochs to the graph.

        Args:
            daqsystem: The DAQ system to add
            ginfo: Current graph info
            daqsystems: The DAQ systems of the session, which the rules read
            saved: The stored mappings between epochs (see get_ingested)

        Returns:
            Updated ndi_time_graphinfo
        """
        # Not daqsystem.epochnodes(), whose values are text, for comparison
        # with MATLAB, with one node per epoch instead of one per clock.
        node_dicts = epochnodes_of(daqsystem)
        if not node_dicts:
            return ginfo
        newnodes = [ndi_time_epochnode.from_dict(n) for n in node_dicts]
        newcost, newmapping = epochgraph_of(node_dicts)

        oldn = len(ginfo.nodes)
        newn = len(newnodes)

        # Extend the graph
        ginfo.nodes.extend(newnodes)

        # Extend cost matrix
        if ginfo.G is None:
            ginfo.G = newcost
        else:
            # Expand existing matrix
            new_G = np.full((oldn + newn, oldn + newn), np.inf)
            new_G[:oldn, :oldn] = ginfo.G
            new_G[oldn:, oldn:] = newcost
            ginfo.G = new_G

        # Extend mapping matrix
        if ginfo.mapping is None:
            ginfo.mapping = newmapping
        else:
            # Expand existing mapping
            new_mapping = [[None] * (oldn + newn) for _ in range(oldn + newn)]
            for i in range(oldn):
                for j in range(oldn):
                    new_mapping[i][j] = ginfo.mapping[i][j]
            for i in range(newn):
                for j in range(newn):
                    new_mapping[oldn + i][oldn + j] = newmapping[i][j]
            ginfo.mapping = new_mapping

        # Extend syncrule_G matrix
        if ginfo.syncrule_G is None:
            ginfo.syncrule_G = np.zeros((oldn + newn, oldn + newn), dtype=int)
        else:
            new_srG = np.zeros((oldn + newn, oldn + newn), dtype=int)
            new_srG[:oldn, :oldn] = ginfo.syncrule_G
            ginfo.syncrule_G = new_srG

        # Add clock-based edges (utc->utc, etc.)
        for i in range(oldn):
            for j in range(oldn, oldn + newn):
                # Check both directions
                cost_ij, map_ij = ginfo.nodes[i].epoch_clock.epochgraph_edge(
                    ginfo.nodes[j].epoch_clock
                )
                if not np.isinf(cost_ij):
                    ginfo.G[i, j] = cost_ij
                    ginfo.mapping[i][j] = map_ij

                cost_ji, map_ji = ginfo.nodes[j].epoch_clock.epochgraph_edge(
                    ginfo.nodes[i].epoch_clock
                )
                if not np.isinf(cost_ji):
                    ginfo.G[j, i] = cost_ji
                    ginfo.mapping[j][i] = map_ji

        # Apply sync rules
        by_name = {objectname_of(d): d for d in daqsystems}
        name = objectname_of(daqsystem)
        by_name.setdefault(name, daqsystem)
        saved = [
            d
            for d in saved
            if name
            in (
                d.document_properties["syncrule_mapping"]["epochnode_a"]["objectname"],
                d.document_properties["syncrule_mapping"]["epochnode_b"]["objectname"],
            )
        ]
        for i in range(oldn):
            for j in range(oldn, oldn + newn):
                self._apply_rules_to_edge(ginfo, i, j, by_name, saved)
                self._apply_rules_to_edge(ginfo, j, i, by_name, saved)

        # Build NetworkX graph
        ginfo.diG = self._build_digraph(ginfo.G)

        return ginfo

    def _apply_rules_to_edge(
        self,
        ginfo: ndi_time_graphinfo,
        i: int,
        j: int,
        daqsystems: dict[str, Any],
        saved: list[ndi_document],
    ) -> None:
        """Apply sync rules to find the best edge between nodes i and j."""
        best_cost = np.inf
        best_mapping = None
        best_rule_idx = 0

        # not to_dict(), which turns the clock into text: the rules need the clock
        node_i = _node_dict(ginfo.nodes[i])
        node_j = _node_dict(ginfo.nodes[j])

        for k, rule in enumerate(self._rules):
            if saved:
                # As in MATLAB: a DAQ system with stored mappings has been
                # ingested, and its files may be gone, so rules are not applied.
                cost, mapping = self.checkingestedrules(saved, rule.id, node_i, node_j)
            else:
                cost, mapping = rule.apply(node_i, node_j, daqsystems.get(node_i["objectname"]))
            if cost is not None and cost < best_cost:
                best_cost = cost
                best_mapping = mapping
                best_rule_idx = k + 1  # 1-indexed

        if best_mapping is not None:
            ginfo.G[i, j] = best_cost
            ginfo.mapping[i][j] = best_mapping
            ginfo.syncrule_G[i, j] = best_rule_idx

    def get_ingested(self) -> list[ndi_document]:
        """The stored mappings between epochs that belong to this graph.

        MATLAB equivalent: ``ndi.time.syncgraph.get_ingested``.

        Returns:
            The 'syncrule_mapping' documents that depend on this syncgraph.
        """
        from ..query import ndi_query

        if self._session is None or not hasattr(self._session, "database_search"):
            return []
        q = ndi_query("").isa("syncrule_mapping") & ndi_query("").depends_on(
            "syncgraph_id", self.id
        )
        return self._session.database_search(q)

    @staticmethod
    def checkingestedrules(
        ingested_syncrule_docs: list[ndi_document],
        ndi_syncrule_obj_id: str,
        gnode_i: dict[str, Any],
        gnode_j: dict[str, Any],
    ) -> tuple[float, ndi_time_timemapping | None]:
        """Look for a mapping between two epoch nodes in stored mappings.

        MATLAB equivalent: ``ndi.time.syncgraph.checkingestedrules``.

        Args:
            ingested_syncrule_docs: Documents as from :meth:`get_ingested`.
            ndi_syncrule_obj_id: The id of the rule that made the mapping.
            gnode_i: The epoch node to convert from.
            gnode_j: The epoch node to convert to.

        Returns:
            Tuple of (cost, mapping), those with the lowest cost, or
            (inf, None) if there is none.
        """

        def key(node: dict[str, Any]) -> tuple[str, ...]:
            fields = ("epoch_id", "epoch_session_id", "epoch_clock", "objectname")
            return tuple(str(node.get(f, "")) for f in fields)

        best: tuple[float, ndi_time_timemapping | None] = (np.inf, None)
        for doc in ingested_syncrule_docs:
            if doc.dependency_value("syncrule_id") != ndi_syncrule_obj_id:
                continue
            stored = doc.document_properties["syncrule_mapping"]
            if key(gnode_i) != key(stored["epochnode_a"]):
                continue
            if key(gnode_j) != key(stored["epochnode_b"]):
                continue
            if stored["cost"] < best[0]:
                best = (float(stored["cost"]), ndi_time_timemapping(stored["mapping"]))
        return best

    def addunderlyingepochs(
        self, ndi_epochset_obj: ndi_epoch_epochset, ginfo: ndi_time_graphinfo | None = None
    ) -> ndi_time_graphinfo:
        """Add the epochs of a probe or element, and those underneath, to the graph.

        MATLAB equivalent: ``ndi.time.syncgraph.addunderlyingepochs``.

        :meth:`graphinfo` has the epochs of the DAQ systems only.
        :meth:`time_convert` calls this for an object that is not in the graph
        yet. The epochs of the object are connected to those underneath them
        (see ``ndi.epoch.epochset.underlyingepochnodes``), down to the DAQ
        systems, and all ``utc`` epochs are connected to each other, as are
        all ``exp_global_time`` epochs.

        Args:
            ndi_epochset_obj: The object to add.
            ginfo: The graph to add it to; by default that of this object.

        Returns:
            The graph, which also becomes the stored graph of this object.
        """
        if not isinstance(ndi_epochset_obj, ndi_epoch_epochset):
            raise TypeError("ndi_epochset_obj must be an ndi.epoch.epochset.")
        if ginfo is None:
            ginfo = self.graphinfo()
        if ginfo.G is None:
            ginfo.G = np.zeros((0, 0))
            ginfo.mapping = []
            ginfo.syncrule_G = np.zeros((0, 0), dtype=int)

        nodes = [_node_dict(n) for n in ginfo.nodes]
        for enode in epochnodes_of(ndi_epochset_obj):
            if findepochnode(enode, nodes):
                continue
            unodes, ucost, umapping = ndi_epochset_obj.underlyingepochnodes(enode)

            oldn = len(nodes)
            where = []  # the index of each unode in the graph
            for unode in unodes:
                found = findepochnode(unode, nodes[:oldn])
                if found:
                    where.append(found[0])
                else:
                    where.append(len(nodes))
                    nodes.append(unode)
                    ginfo.nodes.append(ndi_time_epochnode.from_dict(unode))

            pad = (0, len(nodes) - oldn)
            ginfo.G = np.pad(ginfo.G, pad, constant_values=np.inf)
            ginfo.syncrule_G = np.pad(ginfo.syncrule_G, pad)
            for row in ginfo.mapping:
                row.extend([None] * pad[1])
            ginfo.mapping.extend([None] * len(nodes) for _ in range(pad[1]))
            for a, i in enumerate(where):
                for b, j in enumerate(where):
                    if i >= oldn or j >= oldn:  # known connections do not change
                        ginfo.G[i, j] = ucost[a, b]
                        ginfo.mapping[i][j] = umapping[a][b]

        # Connect all epochs with the same global clock. As in MATLAB, through
        # the epochs of one object: that of the first match for utc, and that
        # of the second for exp_global_time.
        for c, clock in enumerate(
            (ndi_time_clocktype.UTC, ndi_time_clocktype.EXP_GLOBAL_TIME),
        ):
            matches = [i for i, n in enumerate(nodes) if n["epoch_clock"] == clock]
            if len(matches) < 2:
                continue
            hub = nodes[matches[c]]["objectname"]
            for j in matches:
                if nodes[j]["objectname"] != hub:
                    continue
                for k in matches:
                    if j != k:
                        ginfo.G[j, k] = ginfo.G[k, j] = 77
                        ginfo.mapping[j][k] = ginfo.mapping[k][j] = ndi_time_timemapping([1, 0])

        ginfo.diG = self._build_digraph(ginfo.G)
        self._cached_ginfo = ginfo
        return ginfo

    @staticmethod
    def _build_digraph(G: np.ndarray) -> Any:
        """Build a NetworkX DiGraph from the cost matrix."""
        if not HAS_NETWORKX:
            return None

        # Replace inf with 0 for graph construction (no edge)
        G_table = G.copy()
        G_table[np.isinf(G_table)] = 0

        return nx.DiGraph(G_table)

    def _remove_cached_graphinfo(self) -> None:
        """Clear the cached graph info."""
        self._cached_ginfo = None

    def time_convert(
        self,
        timeref_in: ndi_time_timereference,
        t_in: float,
        referent_out: Any,
        clocktype_out: ndi_time_clocktype,
    ) -> tuple[float | None, ndi_time_timereference | None, str]:
        """
        Convert time from one reference to another.

        Args:
            timeref_in: Input time reference
            t_in: Input time value
            referent_out: Target referent object
            clocktype_out: Target clock type

        Returns:
            Tuple of (t_out, timeref_out, message) where:
            - t_out is the converted time (or None if failed)
            - timeref_out is the output ndi_time_timereference (or None if failed)
            - message describes any error
        """
        from .timereference import ndi_time_timereference

        # Same-referent fast path: when the input and output referents are the
        # same object, the conversion can be resolved from the referent's own
        # epochtable without consulting the syncgraph (no DAQ readers, no graph
        # construction). This mirrors ndi.time.syncgraph/time_convert in
        # NDI-matlab, which is the symmetry reference.
        if self._is_same_referent(timeref_in.referent, referent_out) and hasattr(
            timeref_in.referent, "epochtable"
        ):
            return self._same_referent_convert(timeref_in, t_in, referent_out, clocktype_out)

        in_epochid, msg = self._input_epochid(timeref_in, t_in)
        if in_epochid is None:
            return None, None, msg

        ginfo = self.graphinfo()

        # STEP 1: the source node
        source = {
            "objectname": objectname_of(timeref_in.referent),
            "objectclass": objectclass_of(timeref_in.referent),
            "epoch_id": in_epochid,
            "epoch_session_id": _session_id(self._session),
            "epoch_clock": timeref_in.clocktype,
        }
        found = self._findnodes(source, ginfo)
        if not found and isinstance(timeref_in.referent, ndi_epoch_epochset):
            ginfo = self.addunderlyingepochs(timeref_in.referent, ginfo)
            found = self._findnodes(source, ginfo)
        if not found:
            return None, None, "Could not find any such source node."
        if len(found) > 1:
            return None, None, "expected start epochnode to be a single node, but it is not."
        source_idx = found[0]

        # STEP 2: the destination has to match the referent and the clock
        referent = {
            "objectname": objectname_of(referent_out),
            "objectclass": objectclass_of(referent_out),
        }
        destination = {**referent, "epoch_clock": clocktype_out}
        both_global = clocktype_out.is_global() and timeref_in.clocktype.is_global()

        def candidates() -> list[int]:
            dests = self._findnodes(destination, ginfo)
            if both_global:  # the epochs that were running at that time
                t = np.asarray(t_in) + (timeref_in.time or 0)
                dests = [
                    i
                    for i in dests
                    if np.all(ginfo.nodes[i].t0_t1[0] <= t) and np.all(t <= ginfo.nodes[i].t0_t1[1])
                ]
            return dests

        dest_indices = candidates()
        if (
            not dest_indices
            and not self._findnodes(referent, ginfo)
            and isinstance(referent_out, ndi_epoch_epochset)
        ):
            ginfo = self.addunderlyingepochs(referent_out, ginfo)
            dest_indices = candidates()
        if not dest_indices:
            return None, None, "Could not find any such destination node."

        # STEP 3: the shortest path to any of them
        dist = nx.single_source_dijkstra_path_length(ginfo.diG, source_idx, weight="weight")
        reached = [i for i in dest_indices if i in dist]
        if not reached:
            return None, None, "Cannot get there from here, no path"
        shortest = min(dist[i] for i in reached)
        nearest = sorted(
            (i for i in reached if dist[i] == shortest), key=lambda i: ginfo.nodes[i].epoch_id
        )
        if len(nearest) > 1:
            if np.ndim(t_in) == 0 and (t_in == 0 or t_in == -np.inf):
                nearest = nearest[:1]
            elif np.ndim(t_in) == 0 and t_in == np.inf:
                nearest = nearest[-1:]
            else:
                return None, None, "Too many paths, do not yet know which to choose."
        best_path = nx.shortest_path(ginfo.diG, source_idx, nearest[0], weight="weight")

        # Apply mappings along path
        t_out = t_in - (timeref_in.time or 0)
        for i in range(len(best_path) - 1):
            mapping = ginfo.mapping[best_path[i]][best_path[i + 1]]
            if mapping is not None:
                t_out = mapping.map(t_out)

        # Create output time reference
        dest_node = ginfo.nodes[best_path[-1]]
        timeref_out = ndi_time_timereference(
            referent=referent_out,
            clocktype=dest_node.epoch_clock,
            epoch=dest_node.epoch_id,
            time=0,
        )

        return t_out, timeref_out, ""

    @staticmethod
    def _is_same_referent(referent_a: Any, referent_b: Any) -> bool:
        """Return True if two referents denote the same object.

        Uses identity first, then falls back to the referent's own equality
        (``==``) so that two live objects describing the same element compare
        equal, mirroring the MATLAB ``timeref_in.referent == referent_out``
        check.
        """
        if referent_a is referent_b:
            return True
        try:
            return bool(referent_a == referent_b)
        except Exception:
            return False

    @staticmethod
    def _normalize_epochtable(referent: Any) -> list[dict[str, Any]]:
        """Return a referent's epoch table as a list of entries.

        ``ndi.epoch.epochset.epochtable`` returns a ``(table, hash)`` tuple,
        while lightweight referents may return the list directly; accept both.
        """
        et = referent.epochtable()
        if isinstance(et, tuple):
            et = et[0]
        return list(et) if et is not None else []

    @staticmethod
    def _clock_index(entry: dict[str, Any], clocktype: ndi_time_clocktype) -> int | None:
        """Find the index of CLOCKTYPE within an epoch table entry's clocks."""
        clocks = entry.get("epoch_clock", [])
        for k, clk in enumerate(clocks):
            if clk == clocktype:
                return k
        return None

    def _same_referent_convert(
        self,
        timeref_in: ndi_time_timereference,
        t_in: float,
        referent_out: Any,
        clocktype_out: ndi_time_clocktype,
    ) -> tuple[float | None, ndi_time_timereference | None, str]:
        """Resolve a time conversion from a single referent's epoch table.

        Counterpart of the same-referent branch in MATLAB
        ``ndi.time.syncgraph/time_convert``. All inputs share one referent, so
        the epoch (and hence the linear rescaling between two clocks) is read
        straight from the referent's epoch table.
        """
        from .timereference import ndi_time_timereference

        t0 = timeref_in.time or 0.0
        et = self._normalize_epochtable(timeref_in.referent)

        # Step 0: resolve the input epoch id.
        in_epochid = timeref_in.epoch
        if isinstance(in_epochid, (int, np.integer)):
            # Numeric epoch -> id (1-indexed, matching MATLAB epochid()).
            if 1 <= int(in_epochid) <= len(et):
                in_epochid = et[int(in_epochid) - 1].get("epoch_id")
            else:
                return None, None, "ERROR:epochOutOfRange"

        if in_epochid is None or in_epochid == "":
            # Only resolvable for a global clock: find the epoch whose range for
            # this clock contains the requested time.
            if not clocktype_out.is_global() or not timeref_in.clocktype.is_global():
                return None, None, "ERROR:noEpochForLocalClock"
            target = t0 + t_in
            in_epochid = None
            for entry in et:
                k = self._clock_index(entry, timeref_in.clocktype)
                if k is None:
                    continue
                lo, hi = entry["t0_t1"][k]
                if lo <= target <= hi:
                    in_epochid = entry.get("epoch_id")
                    break
            if in_epochid is None:
                return None, None, "ERROR:noParentEpoch"

        # Locate the matching epoch entry.
        match = next((e for e in et if e.get("epoch_id") == in_epochid), None)
        if match is None:
            return None, None, "ERROR:missingEpoch"

        # Same clock: identity conversion.
        if timeref_in.clocktype == clocktype_out:
            timeref_out = ndi_time_timereference(
                referent=referent_out,
                clocktype=clocktype_out,
                epoch=in_epochid,
                time=t0,
            )
            return t_in, timeref_out, ""

        # Different clocks within the epoch: linear rescale between ranges.
        j1 = self._clock_index(match, timeref_in.clocktype)
        j2 = self._clock_index(match, clocktype_out)
        if j1 is None:
            return None, None, "ERROR:noInputClock"
        if j2 is None:
            return None, None, "ERROR:noOutputClock"

        in_lo, in_hi = match["t0_t1"][j1]
        out_lo, out_hi = match["t0_t1"][j2]
        # Correct the input range for the reference time, then rescale (noclip).
        corrected_lo, corrected_hi = in_lo - t0, in_hi - t0
        span = corrected_hi - corrected_lo
        if span == 0:
            return None, None, "ERROR:degenerateRange"
        t_out = out_lo + (t_in - corrected_lo) * (out_hi - out_lo) / span

        timeref_out = ndi_time_timereference(
            referent=referent_out,
            clocktype=clocktype_out,
            epoch=in_epochid,
            time=0,
        )
        return t_out, timeref_out, ""

    def _input_epochid(
        self, timeref_in: ndi_time_timereference, t_in: Any
    ) -> tuple[str | None, str]:
        """The id of the epoch of a time reference, or None and the reason."""
        epoch = timeref_in.epoch
        if isinstance(epoch, str) and epoch:
            return epoch, ""
        et = self._normalize_epochtable(timeref_in.referent)
        if isinstance(epoch, (int, np.integer)):  # an epoch number, from 1
            if 1 <= epoch <= len(et):
                return et[int(epoch) - 1].get("epoch_id"), ""
            return None, "ERROR:epochOutOfRange"
        if not timeref_in.clocktype.is_global():
            return None, "ERROR:noEpochForLocalClock"
        t = np.asarray(t_in) + (timeref_in.time or 0)
        for entry in et:
            k = self._clock_index(entry, timeref_in.clocktype)
            if k is not None:
                lo, hi = entry["t0_t1"][k]
                if np.all(lo <= t) and np.all(t <= hi):
                    return entry.get("epoch_id"), ""
        return None, "ERROR:noParentEpoch"

    @staticmethod
    def _findnodes(epochnode: dict[str, Any], ginfo: ndi_time_graphinfo) -> list[int]:
        """The indexes of the nodes of a graph that match an epoch node."""
        return findepochnode(epochnode, [_node_dict(n) for n in ginfo.nodes])

    def __eq__(self, other: object) -> bool:
        """Check equality of two sync graphs."""
        if not isinstance(other, ndi_time_syncgraph):
            return NotImplemented

        if self._session != other._session:
            return False

        if len(self._rules) != len(other._rules):
            return False

        for r1, r2 in zip(self._rules, other._rules):
            if r1 != r2:
                return False

        return True

    def new_document(self) -> list[ndi_document]:
        """
        Create documents for this sync graph and its rules.

        Returns:
            List of ndi_document objects
        """
        from ..document import ndi_document

        docs = []

        # Create syncgraph document
        sg_doc = ndi_document(
            document_type="daq/syncgraph",
            **{
                "syncgraph.ndi_syncgraph_class": ndi_matlab_classname(self),
                "base.id": self.id,
                "base.session_id": self._session.id() if self._session else "",
            },
        )

        # Add rule dependencies
        for rule in self._rules:
            rule_doc = rule.new_document()
            docs.append(rule_doc)
            sg_doc = sg_doc.add_dependency_value_n("syncrule_id", rule.id)

        docs.insert(0, sg_doc)
        return docs

    def search_query(self) -> Any:
        """Create a search query for this sync graph."""
        from ..query import ndi_query

        return (ndi_query("base.id") == self.id) & (
            ndi_query("base.session_id") == (self._session.id() if self._session else "")
        )
