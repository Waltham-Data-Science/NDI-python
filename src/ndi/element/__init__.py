"""
ndi.element - Base class for data elements.

This module provides the ndi_element class that represents logical
data sources in neuroscience experiments (e.g., electrodes,
stimulators, behavioral sensors).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..documentservice import ndi_documentservice
from ..epoch.epochprobemap import ndi_epoch_epochprobemap
from ..epoch.epochset import ndi_epoch_epochset
from ..ido import ndi_ido
from ..time import ndi_time_clocktype


def _parse_t0_t1(raw: Any) -> list[tuple[float, float]]:
    """Read element_epoch.t0_t1 in MATLAB's on-disk shape.

    MATLAB stores t0_t1 as a 2 x N matrix (schema parameters ``[2, NaN]``),
    one column per epoch clocktype. ``jsonencode`` writes that as either

      * ``[t0, t1]`` -- the flat 2-vector MATLAB emits for the single-clock
        case (a 2x1 collapses on write), or
      * ``[[t0_1, t0_2, ..., t0_N], [t1_1, t1_2, ..., t1_N]]`` -- an outer
        list of length 2 (row 0 = t0's, row 1 = t1's), each inner list of
        length N.

    Returns a list of ``(t0, t1)`` tuples in clock order.
    """
    if not raw:
        return []
    # Flat [t0, t1]: single clocktype, the common case.
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == 2
        and all(isinstance(v, (int, float)) for v in raw)
    ):
        return [(float(raw[0]), float(raw[1]))]
    # MATLAB 2 x N on the wire: outer length 2, each inner length N.
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == 2
        and all(isinstance(row, (list, tuple)) for row in raw)
        and len(raw[0]) == len(raw[1])
    ):
        t0_row, t1_row = raw
        return [(float(t0_row[k]), float(t1_row[k])) for k in range(len(t0_row))]
    return []


def _element_of_its_class(session: Any, document: Any) -> ndi_element:
    """The element object of a document, of the class that the document names."""
    if hasattr(session, "_document_to_object"):
        obj = session._document_to_object(document)
        if isinstance(obj, ndi_element):
            return obj
    return ndi_element(session=session, document=document)


def _parse_direct(value: Any) -> bool:
    """The document's ``element.direct`` flag, as a bool.

    MATLAB counterpart: the ``element.direct`` branch of
    ``+ndi/element.m``'s document constructor, which replaced
    ``logical(eval(...))`` with an explicit parse (NDI-matlab a030c830e):
    the value comes out of a document and must never be run as code.

    Python never used ``eval`` here, so that half has no counterpart -- but
    the same change also widened what is accepted, and ``int("true")``
    raises. A document written by the current MATLAB carrying ``"true"``
    would have failed here with a bare ValueError about base-10 literals,
    which says nothing about which field or which document.

    Args:
        value: the stored flag: a bool, a number, or a string.

    Returns:
        The flag as a bool. An empty value is True, matching MATLAB's
        default for an element that does not say.

    Raises:
        ValueError: if a string is neither a keyword nor a number.
    """
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        return bool(value)
    text = value.strip()
    if text == "":
        return True
    lowered = text.lower()
    if lowered in ("1", "true"):
        return True
    if lowered in ("0", "false"):
        return False
    try:
        return bool(float(text))
    except ValueError:
        raise ValueError(f'element.direct string "{text}" is not a valid boolean.') from None


class ndi_element(ndi_ido, ndi_epoch_epochset, ndi_documentservice):
    """
    Base class for data elements.

    ndi_element represents a logical data source or sink in an experiment.
    Elements can be electrodes, stimulators, behavioral sensors, or
    any other entity that produces or consumes time series data.

    Elements manage epochs through the ndi_epoch_epochset interface and can
    be stored in the database through ndi_documentservice.

    Attributes:
        session: Associated session object
        name: ndi_element name (no whitespace)
        reference: Reference number (non-negative)
        type: ndi_element type identifier (no whitespace)
        underlying_element: ndi_element this depends on (for derived elements)
        direct: If True, epochs come directly from underlying_element
        subject_id: Associated subject document ID
        dependencies: Additional named dependencies

    Example:
        >>> elem = ndi_element(
        ...     session=my_session,
        ...     name='electrode1',
        ...     reference=1,
        ...     type='n-trode',
        ... )
        >>> et, hash_val = elem.epochtable()
    """

    def __init__(
        self,
        session: Any | None = None,
        name: str = "",
        reference: int = 0,
        type: str = "",
        underlying_element: ndi_element | None = None,
        direct: bool = True,
        subject_id: str = "",
        dependencies: dict[str, str] | None = None,
        identifier: str | None = None,
        document: Any | None = None,
    ):
        """
        Create a new ndi_element.

        Can be created from scratch or loaded from a document.

        Args:
            session: ndi_session object with database access
            name: ndi_element name (no whitespace allowed)
            reference: Reference number (non-negative integer)
            type: ndi_element type identifier (no whitespace)
            underlying_element: ndi_element this depends on
            direct: If True, use underlying_element epochs directly
            subject_id: ndi_subject document ID
            dependencies: Dict of named dependencies
            identifier: Optional unique identifier
            document: Optional document to load from
        """
        # Initialize base classes
        ndi_ido.__init__(self, identifier)
        ndi_epoch_epochset.__init__(self)

        # Load from document if provided
        if document is not None and session is not None:
            self._load_from_document(session, document)
            return

        # Validate inputs
        if " " in name or "\t" in name:
            raise ValueError(f"name cannot contain whitespace: '{name}'")
        if " " in type or "\t" in type:
            raise ValueError(f"type cannot contain whitespace: '{type}'")
        if reference < 0:
            raise ValueError(f"reference must be non-negative: {reference}")

        # If underlying_element provided, inherit subject_id
        if underlying_element is not None and subject_id == "":
            subject_id = underlying_element.subject_id

        self._session = session
        self._name = name
        self._reference = reference
        self._type = type
        self._underlying_element = underlying_element
        self._direct = direct
        self._subject_id = subject_id
        self._dependencies = dependencies or {}

    def _load_from_document(self, session: Any, document: Any) -> None:
        """Load element from a document."""
        props = getattr(document, "document_properties", document)

        # Get basic properties from the element dict
        elem = props.get("element", {}) if isinstance(props, dict) else {}
        self._name = elem.get("name", "")
        ref = elem.get("reference", 0)
        self._reference = int(ref) if ref != "" else 0
        self._type = elem.get("type", "")
        self._direct = _parse_direct(elem.get("direct", True))

        # Get ID from base
        base = props.get("base", {}) if isinstance(props, dict) else {}
        if "id" in base:
            self._id = base["id"]

        self._session = session
        self._subject_id = document.dependency_value("subject_id", error_if_not_found=False) or ""
        self._underlying_element = None
        self._dependencies = {}

        # Load underlying element if dependency exists
        underlying_id = document.dependency_value("underlying_element_id", error_if_not_found=False)
        if underlying_id:
            from ..query import ndi_query

            q = ndi_query("base.id") == underlying_id
            docs = session.database_search(q)
            if len(docs) == 1:
                # as its own class: a probe finds its epochs in the DAQ
                # systems, which a plain ndi_element does not
                self._underlying_element = _element_of_its_class(session, docs[0])

    @property
    def session(self) -> Any:
        """Get the session."""
        return self._session

    @property
    def name(self) -> str:
        """Get the element name."""
        return self._name

    @property
    def reference(self) -> int:
        """Get the reference number."""
        return self._reference

    @property
    def type(self) -> str:
        """Get the element type."""
        return self._type

    @property
    def underlying_element(self) -> ndi_element | None:
        """Get the underlying element."""
        return self._underlying_element

    @property
    def direct(self) -> bool:
        """Get the direct flag."""
        return self._direct

    @property
    def subject_id(self) -> str:
        """Get the subject ID."""
        return self._subject_id

    @property
    def dependencies(self) -> dict[str, str]:
        """Get additional dependencies."""
        return self._dependencies

    def ndi_element_class(self) -> str:
        """Return the NDI element class name for document storage.

        MATLAB equivalent: ``class(ndi_element_obj)``

        Returns the MATLAB-compatible class name string used in the
        ``element.ndi_element_class`` document field.  Subclasses
        override this to return their own class name.

        Returns:
            MATLAB class name string, e.g. ``'ndi.element'``.
        """
        return "ndi.element"

    def elementstring(self) -> str:
        """
        Format element as human-readable string.

        Returns:
            String in format "name | reference"
        """
        return f"{self._name} | {self._reference}"

    # =========================================================================
    # ndi_epoch_epochset Implementation
    # =========================================================================

    def buildepochtable(self) -> list[dict[str, Any]]:
        """
        Build the epoch table for this element.

        If direct=True, uses underlying_element's epochs directly.
        If direct=False, loads registered epochs from the database.

        Returns:
            List of epoch table entries
        """
        if self._direct and self._underlying_element is not None:
            # Use underlying element's epochs directly
            return self._build_direct_epochtable()
        else:
            # Load registered epochs from database
            return self._build_registered_epochtable()

    def _build_direct_epochtable(self) -> list[dict[str, Any]]:
        """Build epoch table from underlying element.

        NOT sorted here, deliberately. A direct element's epochs ARE the
        underlying element's, and the two are paired by position -- MATLAB's
        direct branch is literally ``ib = 1:numel(underlying_et)``. Re-ordering
        them would break that pairing and would also disagree with whatever
        order the underlying element (a daq system, through its file
        navigator) established for its own epochs. Registered epochs are the
        ones with no order of their own, and those are alphabetised in
        :meth:`_build_registered_epochtable`.
        """
        if self._underlying_element is None:
            return []

        underlying_et, _ = self._underlying_element.epochtable()
        et = []

        for i, entry in enumerate(underlying_et):
            et.append(
                {
                    "epoch_number": i + 1,
                    "epoch_id": entry.get("epoch_id", ""),
                    "epoch_session_id": entry.get("epoch_session_id", ""),
                    "epochprobemap": entry.get("epochprobemap", []),
                    "epoch_clock": entry.get("epoch_clock", []),
                    "t0_t1": entry.get("t0_t1", []),
                    "underlying_epochs": {
                        "underlying": self._underlying_element,
                        "epoch_id": entry.get("epoch_id", ""),
                        "epoch_session_id": entry.get("epoch_session_id", ""),
                        "epochprobemap": entry.get("epochprobemap", []),
                        "epoch_clock": entry.get("epoch_clock", []),
                        "t0_t1": entry.get("t0_t1", []),
                    },
                }
            )

        return et

    def _build_registered_epochtable(self) -> list[dict[str, Any]]:
        """Build epoch table from registered epochs in database."""
        if self._session is None:
            return []

        from ..query import ndi_query

        # ndi_query for registered epochs
        q = ndi_query("").isa("element_epoch") & ndi_query("").depends_on("element_id", self.id)
        epoch_docs = self._session.database_search(q)

        # ALPHABETICAL BY epoch_id, and only that.
        #
        # database_search returns documents in the backend's natural row
        # order, which is neither insertion order nor any order a caller could
        # predict -- five epochs added as epoch_1..epoch_5 came back as
        # epoch_4, epoch_5, epoch_1, epoch_3, epoch_2. It was at least STABLE
        # for a given database, which is why round-trips inside one language
        # did not break; it was still the wrong order to show a user, and the
        # wrong order to hand anything that pairs epochs by position.
        #
        # MATLAB sorts here already, though not visibly: ndi.element's
        # buildepochtable maps added epochs with
        #     [c,ia,ib] = intersect({et_added.epoch_id}, {underlying_et.epoch_id})
        # and intersect returns its output sorted. So alphabetising matches
        # MATLAB rather than inventing a convention for this port.
        #
        # Plain codepoint order on the raw id: NO case folding and NO
        # locale-aware collation, both of which look like improvements and
        # would diverge from intersect the moment an epoch_id carried a
        # capital letter. It follows that epoch_10 sorts before epoch_2, since
        # the ids are not zero-padded. That is intended, not an oversight.
        epoch_docs = sorted(epoch_docs, key=_registered_epoch_sort_key)

        # document_properties is a DICT. This function used attribute access on
        # it (props.element_epoch, props.epochid), so every call raised
        # AttributeError and no registered epoch table has ever been built.
        # The two shape assumptions below were wrong for the same reason --
        # nothing ever reached them:
        #
        #   * element_epoch.epoch_clock is a STRING (the schema stores one
        #     clock name), so iterating it yielded single characters;
        #   * element_epoch.t0_t1 is a flat [t0, t1] pair, so iterating it
        #     yielded floats and the isinstance check discarded every one,
        #     leaving t0_t1 empty.
        #
        # Both are still accepted in their list forms, since a document
        # written by another tool may carry either.
        et = []
        for i, doc in enumerate(epoch_docs):
            props = doc.document_properties
            element_epoch = props.get("element_epoch", {}) or {}

            # Parse epoch_clock (a string, or a list of them). An epoch with
            # more than one clock has their names in one string, with commas
            # between them, and one column of t0_t1 for each.
            clock_raw = element_epoch.get("epoch_clock", [])
            if isinstance(clock_raw, str):
                clock_raw = [c.strip() for c in clock_raw.split(",")]
            elif isinstance(clock_raw, ndi_time_clocktype):
                clock_raw = [clock_raw]
            epoch_clock = []
            for c in clock_raw:
                if isinstance(c, ndi_time_clocktype):
                    epoch_clock.append(c)
                elif isinstance(c, str) and c:
                    epoch_clock.append(ndi_time_clocktype(c))

            t0_t1 = _parse_t0_t1(element_epoch.get("t0_t1", []))

            et.append(
                {
                    "epoch_number": i + 1,
                    "epoch_id": (props.get("epochid", {}) or {}).get("epochid", ""),
                    "epoch_session_id": self._session.id() if self._session else "",
                    "epochprobemap": [],  # Registered epochs don't have probepmaps
                    "epoch_clock": epoch_clock,
                    "t0_t1": t0_t1,
                    "underlying_epochs": {},
                }
            )

        return self._link_to_underlying_epochs(et)

    def _link_to_underlying_epochs(self, et: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Give each registered epoch the epoch of the underlying element it is from.

        As in MATLAB's ``ndi.element/buildepochtable``: only the registered
        epochs that the underlying element has as well are returned, unless
        there are none, which is legal; then all are returned and the n-th
        belongs to the n-th epoch of the underlying element. (MATLAB raises
        an error if the underlying element has fewer; here the others are not
        linked.)
        """
        if self._underlying_element is None:
            return et
        underlying_et, _ = self._underlying_element.epochtable()
        by_id = {entry.get("epoch_id", ""): entry for entry in underlying_et}
        shared = [entry for entry in et if entry["epoch_id"] in by_id]
        if shared:
            pairs = [(entry, by_id[entry["epoch_id"]]) for entry in shared]
        else:
            pairs = list(zip(et, underlying_et))
        for entry, source in pairs:
            entry["underlying_epochs"] = {
                "underlying": self._underlying_element,
                "epoch_id": source.get("epoch_id", ""),
                "epoch_session_id": source.get("epoch_session_id", ""),
                "epochprobemap": source.get("epochprobemap", []),
                "epoch_clock": source.get("epoch_clock", []),
                "t0_t1": source.get("t0_t1", []),
            }
        et = shared or et
        for i, entry in enumerate(et):
            entry["epoch_number"] = i + 1
        return et

    def epochsetname(self) -> str:
        """Return the name of this epoch set."""
        return f"element: {self._name} | {self._reference}"

    def issyncgraphroot(self) -> bool:
        """
        Check if this element is a sync graph root.

        Elements are typically roots (return True) unless they
        have underlying elements to traverse.

        Returns:
            True to stop traversal, False to continue
        """
        return self._underlying_element is None

    # =========================================================================
    # ndi_epoch_epoch Management
    # =========================================================================

    def addepoch(
        self,
        epoch_id: str,
        epoch_clock: list[ndi_time_clocktype],
        t0_t1: list[tuple[float, float]],
        *,
        add_to_database: bool = True,
    ) -> tuple[ndi_element, Any]:
        """
        Add a new epoch to this element.

        Creates and stores an epoch document in the database.

        Args:
            epoch_id: Unique identifier for the epoch
            epoch_clock: List of clock types
            t0_t1: List of (t0, t1) time ranges
            add_to_database: When False, the document is built and returned
                but NOT added, leaving the caller to attach files to it first
                and add it themselves. MATLAB expresses the same thing with
                ``nargout<2``: "if a second output is requested, the DOC is
                NOT added to the database". Python has no ``nargout``, so the
                deferral is an explicit argument.

        Returns:
            Tuple of (self, epoch_document)

        Raises:
            ValueError: If direct=True (can't add epochs to direct elements)
        """
        if self._direct:
            raise ValueError("Cannot add epochs to direct elements")

        if self._session is None:
            raise ValueError("ndi_session required to add epochs")

        from ..document import ndi_document

        # element_epoch.epoch_clock is a STRING in the schema, and t0_t1 is a
        # 2-row matrix -- the shapes MATLAB writes:
        #
        #     epochclockstr = epochclock.ndi_clocktype2char();
        #     t0_t1_input   = vlt.data.colvec(t0_t1);
        #
        # Passing a list for epoch_clock made every addepoch fail DID
        # validation with "Invalid non-char sub-field
        # element_epoch.epoch_clock", so no epoch document has ever been
        # storable through this method.
        clocks = list(epoch_clock) if isinstance(epoch_clock, (list, tuple)) else [epoch_clock]
        if len(clocks) != 1:
            raise ValueError(
                f"element_epoch stores a single epoch_clock string, so exactly one "
                f"clock type may be given; got {len(clocks)}."
            )

        ranges = list(t0_t1)
        if ranges and not isinstance(ranges[0], (list, tuple)):
            ranges = [ranges]  # a bare (t0, t1) pair
        if len(ranges) != 1:
            raise ValueError(f"element_epoch stores one [t0 t1] pair per epoch; got {len(ranges)}.")
        t0, t1 = float(ranges[0][0]), float(ranges[0][1])

        # Create epoch document
        doc = ndi_document(
            "element_epoch",
            **{
                "element_epoch.epoch_clock": str(clocks[0]),
                "element_epoch.t0_t1": [t0, t1],
                "epochid.epochid": epoch_id,
            },
        )
        doc.set_dependency_value("element_id", self.id)
        doc.set_session_id(self._session.id())

        if add_to_database:
            self._session.database_add(doc)
            # Clear cache
            self.resetepochtable()

        return self, doc

    def loadaddedepochs(self) -> tuple[list[dict[str, Any]], list[Any]]:
        """
        Load registered epochs from the database.

        Returns:
            Tuple of (epoch_table, epoch_documents)
        """
        if self._session is None:
            return [], []

        from ..query import ndi_query

        q = ndi_query("").isa("element_epoch") & ndi_query("").depends_on("element_id", self.id)
        epoch_docs = self._session.database_search(q)

        et = self._build_registered_epochtable()

        return et, epoch_docs

    # =========================================================================
    # ndi_documentservice Implementation
    # =========================================================================

    def newdocument(self) -> Any:
        """
        Create a new document for this element.

        Returns:
            ndi_document representing this element
        """
        from ..document import ndi_document

        doc = ndi_document(
            "element",
            **{
                "element.ndi_element_class": self.ndi_element_class(),
                "element.name": self._name,
                "element.reference": self._reference,
                "element.type": self._type,
                "element.direct": self._direct,
                "base.id": self.id,
            },
        )

        # Set session ID
        if self._session is not None:
            doc.set_session_id(self._session.id())

        # Set dependencies
        if self._subject_id:
            doc.set_dependency_value("subject_id", self._subject_id)

        if self._underlying_element is not None:
            doc.set_dependency_value("underlying_element_id", self._underlying_element.id)

        for name, value in self._dependencies.items():
            doc.set_dependency_value(name, value)

        return doc

    def searchquery(self) -> Any:
        """
        Create a query to find this element.

        MATLAB equivalent: ``ndi.element/searchquery``

        Builds a query matching session_id, element name, type,
        ndi_element_class, and reference — the same fields used
        by the MATLAB implementation.

        Returns:
            ndi_query matching this element's document
        """
        from ..query import ndi_query

        q = self._session.searchquery() if self._session is not None else ndi_query("")
        q = q & (ndi_query("element.name") == self._name)
        q = q & (ndi_query("element.type") == self._type)
        q = q & (ndi_query("element.ndi_element_class") == self.ndi_element_class())
        q = q & (ndi_query("element.reference") == self._reference)
        return q

    # =========================================================================
    # ndi_cache Management
    # =========================================================================

    def getcache(self) -> tuple[Any | None, str]:
        """
        Get the session cache for this element.

        Returns:
            Tuple of (cache_object, cache_key)
        """
        if self._session is None:
            return None, ""

        cache = getattr(self._session, "cache", None)
        key = f"element_{self.id}"

        return cache, key

    # =========================================================================
    # Equality and Hashing
    # =========================================================================

    def __eq__(self, other: Any) -> bool:
        """Test equality by name, reference, and type."""
        if not isinstance(other, ndi_element):
            return False
        return (
            self._name == other._name
            and self._reference == other._reference
            and self._type == other._type
        )

    def __hash__(self) -> int:
        """Hash by ID."""
        return hash(self.id)

    def __repr__(self) -> str:
        """String representation."""
        return f"ndi_element({self._name}|{self._reference}|{self._type})"


def _registered_epoch_sort_key(doc: Any) -> str:
    """A registered epoch document's ``epoch_id``, for alphabetical ordering.

    A document with no readable ``epochid.epochid`` sorts as ``""`` -- first,
    and stably among its peers, since Python's sort is stable. Raising instead
    would let one malformed document cost the whole epoch table, which is a
    worse trade than an oddly placed row.
    """
    try:
        return str((doc.document_properties.get("epochid", {}) or {}).get("epochid", "") or "")
    except Exception:  # noqa: BLE001 - a document that will not answer sorts first
        return ""
