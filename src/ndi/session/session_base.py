"""
ndi.session.session_base - Base class for NDI sessions.

This module provides the ndi_session abstract base class that manages
NDI experiments including DAQ systems, database, syncgraph, and probes.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..cache import ndi_cache
from ..database import ndi_database
from ..document import ndi_document
from ..ido import ndi_ido
from ..query import ndi_query
from ..time.syncgraph import ndi_time_syncgraph
from ..time.syncrule_base import ndi_time_syncrule
from ..util.classname import ndi_matlab_classname

logger = logging.getLogger(__name__)


def _element_doc_id(document: Any) -> str:
    """The base.id of a document, for a log line, without ever raising."""
    doc_id = getattr(document, "id", None)
    if doc_id:
        return str(doc_id)
    props = getattr(document, "document_properties", None)
    if isinstance(props, dict):
        return str(props.get("base", {}).get("id", "<unknown id>"))
    return "<unknown id>"


def _element_doc_class(document: Any) -> str:
    """The stored element.ndi_element_class, for a log line, without raising."""
    props = getattr(document, "document_properties", None)
    if isinstance(props, dict):
        element = props.get("element", {})
        if isinstance(element, dict):
            return str(element.get("ndi_element_class", ""))
    return ""


def empty_id() -> str:
    """
    Produce the empty session ID.

    Returns a string that indicates "no specific session"
    or "applies in any session".

    Returns:
        String '0000000000000000_0000000000000000'
    """
    ido = ndi_ido()
    base_id = ido.id
    # Replace all non-underscore characters with '0'
    return "".join("0" if c != "_" else "_" for c in base_id)


def _binary_handle(file_path):
    """Open a binary document file with MATLAB's attribute name on it.

    MATLAB's ``database_openbinarydoc`` returns an ``ndi.database.binarydoc``
    carrying ``fullpathfilename`` -- session.m uses it itself, as the key
    for its autoclose listeners. Python returned a bare file object, so
    code written against the documented MATLAB API broke here even though
    the information was present the whole time under a different name
    (``.name``).

    The returned object is still an ordinary file object, so every existing
    caller is unaffected; it simply also answers to the MATLAB name.

    Not yet symmetric: MATLAB takes an ``autoClose`` option implemented
    with object-destruction listeners. The Python idiom would be a context
    manager rather than a listener, which is a design decision rather than
    an attribute, so it is left for its own change.
    """
    fh = open(file_path, "rb")
    fh.fullpathfilename = str(file_path)
    return fh


class ndi_session(ABC):
    """
    Abstract base class for NDI sessions.

    ndi_session represents a neuroscience experiment/recording session and
    provides access to:
    - ndi_database for document storage
    - DAQ systems for data acquisition
    - ndi_time_syncgraph for time synchronization
    - ndi_cache for performance optimization

    Subclasses must implement:
    - getpath(): Return the storage path
    - creator_args(): Return arguments needed to recreate the session

    Attributes:
        reference: Human-readable session reference
        identifier: Unique session ID

    Example:
        >>> session = ndi_session_dir('/path/to/experiment')
        >>> session.daqsystem_add(my_daq)
        >>> docs = session.database_search(ndi_query('element.type') == 'probe')

    CROSS-LANGUAGE NAMING
    Methods that mirror MATLAB keep MATLAB's exact name, and each also has a
    snake_case alias bound to the same function -- ``isIngestedInDataset`` and
    ``is_ingested_in_dataset`` are one method under two names. Neither
    audience should have to remember which spelling a given method happens to
    carry: a script ported from MATLAB keeps working, and Python code can read
    idiomatically. ``is_fully_ingested`` is the one method whose Python name
    differs in more than case, so MATLAB's ``isIngested`` is aliased onto it.

    """

    def __init__(self, reference: str):
        """
        Create a new ndi_session.

        Args:
            reference: Human-readable reference for the session
        """
        self._reference = reference
        self._identifier = ndi_ido().id
        self._syncgraph: ndi_time_syncgraph | None = None
        self._cache = ndi_cache()
        self._database: ndi_database | None = None
        self._cloud_client: Any = None

    @property
    def reference(self) -> str:
        """Get the session reference."""
        return self._reference

    @property
    def identifier(self) -> str:
        """Get the unique session identifier."""
        return self._identifier

    def id(self) -> str:
        """
        Get the unique session identifier.

        Returns:
            The session's unique identifier string.
        """
        return self._identifier

    def unique_reference_string(self) -> str:
        """
        Return the unique reference string for this session.

        MATLAB equivalent: ``ndi.session/unique_reference_string``

        Returns a combination of the reference and identifier joined
        with ``'_'``.

        .. deprecated::
            Use :meth:`id` instead.

        Returns:
            String of the form ``'{reference}_{identifier}'``
        """
        import warnings

        warnings.warn(
            "unique_reference_string is deprecated, use id() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return f"{self._reference}_{self._identifier}"

    @property
    def syncgraph(self) -> ndi_time_syncgraph | None:
        """Get the session's syncgraph."""
        return self._syncgraph

    @property
    def cache(self) -> ndi_cache:
        """Get the session's cache."""
        return self._cache

    @property
    def database(self) -> ndi_database | None:
        """Get the session's database."""
        return self._database

    @property
    def cloud_client(self) -> Any:
        """Get the cloud client for on-demand file fetching."""
        return self._cloud_client

    @cloud_client.setter
    def cloud_client(self, value: Any) -> None:
        """Set the cloud client for on-demand file fetching."""
        self._cloud_client = value

    # =========================================================================
    # DAQ System Methods
    # =========================================================================

    def daqsystem_add(self, dev: Any) -> ndi_session:
        """
        Add a DAQ system to the session.

        Args:
            dev: The ndi_daq_system object to add

        Returns:
            self for chaining

        Raises:
            TypeError: If dev is not a ndi_daq_system
            ValueError: If DAQ system already exists
        """
        from ..daq.system import ndi_daq_system

        if not isinstance(dev, ndi_daq_system):
            raise TypeError("dev must be an ndi.daq.ndi_daq_system")

        # Set the session on the DAQ system
        dev = dev.set_session(self)

        # Check if already exists
        sq = dev.searchquery()
        search_result = self.database_search(sq)

        # Also check by name
        sq1 = ndi_query("").isa("daqsystem") & (ndi_query("base.name") == dev.name)
        search_result1 = self.database_search(sq1)

        if len(search_result) == 0 and len(search_result1) == 0:
            # Can add to database
            doc_set = dev.newdocument()
            if not isinstance(doc_set, list):
                doc_set = [doc_set]
            for doc in doc_set:
                self.database_add(doc)
        else:
            raise ValueError(f"DAQ system '{dev.name}' or one with same ID already exists")

        return self

    def daqsystem_rm(self, dev: Any) -> ndi_session:
        """
        Remove a DAQ system from the session.

        Args:
            dev: The ndi_daq_system to remove

        Returns:
            self for chaining

        Raises:
            TypeError: If dev is not a ndi_daq_system
            ValueError: If DAQ system not found
        """
        from ..daq.system import ndi_daq_system

        if not isinstance(dev, ndi_daq_system):
            raise TypeError("dev must be an ndi.daq.ndi_daq_system")

        # ``name`` is a regular expression; anchor it so that removing
        # 'vhneuropixelsGLX' does not also remove 'vhneuropixelsGLX_nidq'.
        daqsys = self.daqsystem_load(name=self._exact_name_regexp(dev.name))
        if not daqsys:
            raise ValueError(f"No DAQ system named '{dev.name}' found")

        if not isinstance(daqsys, list):
            daqsys = [daqsys]

        for daq in daqsys:
            docs = self.database_search(daq.searchquery())
            for doc in docs:
                # Remove dependencies first
                names, deps = doc.dependency()
                for dep in deps:
                    dep_docs = self.database_search(ndi_query("base.id") == dep["value"])
                    for dep_doc in dep_docs:
                        self.database_rm(dep_doc)
                # Remove the document itself
                self.database_rm(doc)

        return self

    @staticmethod
    def isMatchAllRegexp(value: Any) -> bool:
        """Does the regular expression VALUE match every string?

        MATLAB equivalent: ``ndi.session.isMatchAllRegexp``

        True for the patterns commonly used to mean "any value": ``'(.*)'``
        and ``'.*'``, optionally anchored with ``'^'`` and/or ``'$'``. False
        for anything else, including non-text values. Used by
        :meth:`daqsystem_load` to drop a ``name`` search that would match
        every DAQ system.
        """
        if not isinstance(value, str):
            return False
        v = value
        if v.startswith("^"):
            v = v[1:]
        if v.endswith("$"):
            v = v[:-1]
        return v in ("(.*)", ".*")

    #: snake_case alias, as for every MATLAB-named method on this class.
    is_match_all_regexp = isMatchAllRegexp

    @staticmethod
    def _exact_name_regexp(name: str) -> str:
        """A ``daqsystem_load`` name regexp that matches NAME and nothing else.

        ``daqsystem_load``'s ``name`` is an unanchored regular expression, so
        a bare 'vhneuropixelsGLX' also matches 'vhneuropixelsGLX_nidq'.
        MATLAB callers write ``['^' regexptranslate('escape', name) '$']``.
        """
        return "^" + re.escape(str(name)) + "$"

    def daqsystem_load(self, name: str | None = None, **kwargs) -> list[Any] | Any | None:
        """
        Load DAQ systems from the session.

        Args:
            name: Optional name pattern to match (regex)
            **kwargs: Additional field=value pairs to match

        Returns:
            List of ndi_daq_system objects, single ndi_daq_system if only one,
            or None if none found.

        A ``name`` that matches every name, such as ``'(.*)'`` or ``'.*'``,
        is dropped from the search rather than sent to the database as a
        regular expression: every DAQ system has a name, so the result is the
        same, and a regular-expression search is slow on large databases.
        ``daqsystem_load(name='(.*)')`` is therefore the same search as
        ``daqsystem_load()``. See :meth:`isMatchAllRegexp`.

        Example:
            >>> all_daqs = session.daqsystem_load(name='(.*)')
            >>> intan_daq = session.daqsystem_load(name='Intan')
        """

        # Build query
        q = ndi_query("").isa("daqsystem")
        q = q & (ndi_query("base.session_id") == self.id())

        # Add name filter (using regex match for compatibility). A pattern
        # that matches every name is skipped: it cannot narrow the result and
        # a regexp search costs as much as the rest of the query again.
        if name is not None and not self.isMatchAllRegexp(name):
            q = q & (ndi_query("base.name").match(name))

        # Add other filters
        for field, value in kwargs.items():
            if field == "name":
                continue  # Already handled
            q = q & (ndi_query(field) == value)

        # Search database
        dev_docs = self.database_search(q)

        # Convert to ndi_daq_system objects.
        #
        # Failures are NOT swallowed. MATLAB's ndi.session/daqsystem_load calls
        # ndi_document2ndi_object in a bare loop, so a document naming a class
        # that cannot be constructed raises there; catching it here was a silent
        # divergence. It also hid real gaps: a DAQ system whose class is missing
        # from this port simply vanished from the returned list, so the only
        # symptom was a session that reported fewer DAQ systems than it stored
        # -- which is how the absent image/imageseries path (#71) stayed
        # invisible behind a count mismatch instead of naming itself.
        dev = []
        for doc in dev_docs:
            daq = self._document_to_object(doc)
            if daq is not None:
                dev.append(daq)

        if len(dev) == 0:
            return None
        elif len(dev) == 1:
            return dev[0]
        else:
            return dev

    def daqsystem_clear(self) -> ndi_session:
        """
        Remove all DAQ systems from the session.

        Returns:
            self for chaining
        """
        devs = self.daqsystem_load(name="(.*)")
        if devs is not None:
            if not isinstance(devs, list):
                devs = [devs]
            for dev in devs:
                self.daqsystem_rm(dev)
        return self

    # =========================================================================
    # ndi_database Methods
    # =========================================================================

    def database_add(
        self,
        document: ndi_document | list[ndi_document],
        *,
        restore_deleted_id: bool = False,
    ) -> ndi_session:
        """
        Add a document to the session database.

        MATLAB equivalent: ``ndi.session/database_add``

        Args:
            document: ndi_document or list of Documents to add
            restore_deleted_id: Allow a document whose id was previously
                deleted from this session to be added again. Use only when
                restoring that same document, e.g. from the cloud
                (NDI-matlab#1238). MATLAB's ``'RestoreDeletedId'``.

        Returns:
            self for chaining

        Raises:
            ValueError: If document session_id doesn't match
        """
        if self._database is None:
            raise RuntimeError("ndi_session has no database")

        if not isinstance(document, list):
            document = [document]

        # Validate and set session IDs
        for doc in document:
            session_id = doc.session_id
            if session_id and session_id != self.id() and session_id != empty_id():
                raise ValueError(
                    f"ndi_document session_id '{session_id}' doesn't match "
                    f"session id '{self.id()}'"
                )
            # Set session ID if empty or unset
            if not session_id or session_id == empty_id():
                doc = doc.set_session_id(self.id())

            self._database.add(doc, restore_deleted_id=restore_deleted_id)

        return self

    def database_rm(
        self,
        doc_or_id: ndi_document | str | list[ndi_document | str],
        error_if_not_found: bool = False,
    ) -> ndi_session:
        """
        Remove a document from the session database.

        Args:
            doc_or_id: ndi_document, document ID, or list of either
            error_if_not_found: If True, raise when an id to be removed is
                not in the database. The default is forgiving on purpose:
                the point of a removal is that the document ends up gone,
                so an id someone else already deleted counts as success.
                MATLAB equivalent: ``ErrIfNotFound``.

        Returns:
            self for chaining
        """
        if self._database is None:
            raise RuntimeError("ndi_session has no database")

        if not isinstance(doc_or_id, list):
            doc_or_id = [doc_or_id]

        doc_list = self._docinput2docs(doc_or_id)

        # Dependents first, then the documents themselves -- and each id
        # exactly once. A document can arrive by both routes: removing a
        # daqsystem's daqreader also finds the daqsystem, and doc_list may
        # repeat an id by itself. Removing one twice used to be harmless
        # because the second delete was swallowed; with error_if_not_found
        # it would report a document as missing that this very call had
        # just removed. MATLAB's ndi.session/database_rm de-duplicates in
        # the same order for the same reason.
        on_missing = "error" if error_if_not_found else "ignore"
        seen: set[str] = set()
        to_remove: list[ndi_document] = []
        for doc in doc_list:
            to_remove.extend(self._find_all_dependencies(doc))
        to_remove.extend(doc_list)

        for doc in to_remove:
            doc_id = doc.id if isinstance(doc, ndi_document) else doc
            if doc_id in seen:
                continue
            seen.add(doc_id)
            self._database.remove(doc, on_missing=on_missing)

        return self

    def database_search(self, query: ndi_query) -> list[ndi_document]:
        """
        Search for documents in the session database.

        Args:
            query: ndi_query to match

        Returns:
            List of matching Documents
        """
        if self._database is None:
            return []

        # Add session filter
        in_session = ndi_query("base.session_id") == self.id()
        return self._database.search(query & in_session)

    def database_clear(self, areyousure: str) -> ndi_session:
        """
        Delete all documents from the database.

        Args:
            areyousure: Must be 'yes' to proceed

        Returns:
            self for chaining
        """
        if areyousure.lower() != "yes":
            return self

        if self._database is not None:
            all_docs = self._database.search()
            for doc in all_docs:
                self._database.remove(doc)

        return self

    def validate_documents(self, documents: ndi_document | list[ndi_document]) -> tuple[bool, str]:
        """
        Validate that documents belong to this session.

        Args:
            documents: ndi_document or list to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not isinstance(documents, list):
            documents = [documents]

        for doc in documents:
            if not isinstance(doc, ndi_document):
                return False, "All entries must be ndi_document objects"

            session_id = doc.session_id
            if session_id != self.id() and session_id != empty_id():
                return False, (
                    f"ndi_document {doc.id} has session_id '{session_id}' "
                    f"which doesn't match session id '{self.id()}'"
                )

        return True, ""

    # =========================================================================
    # Binary ndi_document Methods
    # =========================================================================

    def database_openbinarydoc(
        self,
        doc_or_id: ndi_document | str,
        filename: str,
    ) -> Any:
        """
        Open a binary document for reading.

        Args:
            doc_or_id: ndi_document or document ID
            filename: Name of the binary file

        Returns:
            File-like object for reading

        Note:
            The file must be closed with database_closebinarydoc()
        """
        if self._database is None:
            raise RuntimeError("ndi_session has no database")

        doc_id = doc_or_id.id if isinstance(doc_or_id, ndi_document) else doc_or_id
        doc = self._database.read(doc_id)
        if doc is None:
            raise FileNotFoundError(f"ndi_document {doc_id} not found")

        # DID resolves the location and retrieves a remote one through NDI's
        # handler, exactly as NDI-matlab's do_openbinarydoc does. It raises
        # FileAccessError -- a FileNotFoundError -- when nothing is reachable,
        # naming the locations it tried, so no existence check is needed here.
        try:
            file_path = self._database.open_binary(doc_id, filename)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Binary file '{filename}' not found for document {doc_id}. "
                f"If this is a cloud dataset, ensure NDI_CLOUD_USERNAME and "
                f"NDI_CLOUD_PASSWORD environment variables are set, or pass "
                f"a cloud_client to the session/dataset. ({exc})"
            ) from exc

        return _binary_handle(file_path)

    def database_existbinarydoc(
        self,
        doc_or_id: ndi_document | str,
        filename: str,
    ) -> tuple[bool, Path | None]:
        """
        Check if a binary document exists.

        Args:
            doc_or_id: ndi_document or document ID
            filename: Name of the binary file

        Returns:
            Tuple of (exists, file_path)
        """
        if self._database is None:
            return False, None

        doc_id = doc_or_id.id if isinstance(doc_or_id, ndi_document) else doc_or_id
        doc = self._database.read(doc_id)
        if doc is None:
            return False, None

        return self._database.exist_binary(doc_id, filename)

    def database_closebinarydoc(self, file_obj: Any) -> None:
        """
        Close a binary document file.

        Args:
            file_obj: File object to close
        """
        if hasattr(file_obj, "close"):
            file_obj.close()

    def syncgraph_addrule(self, rule: ndi_time_syncrule) -> ndi_session:
        """
        Add a sync rule to the session's syncgraph.

        Args:
            rule: ndi_time_syncrule to add

        Returns:
            self for chaining
        """
        if self._syncgraph is None:
            self._syncgraph = ndi_time_syncgraph(self)

        num_rules_before = len(self._syncgraph.rules)
        self._syncgraph.add_rule(rule)
        if len(self._syncgraph.rules) == num_rules_before:
            # The rule was already part of the syncgraph, so there is nothing
            # to store. Rewriting the syncgraph document here would delete the
            # documents that depend on it, including the synchronization
            # mappings of an ingested session.
            return self
        self._update_syncgraph_in_db()
        return self

    def syncgraph_rmrule(self, index: int) -> ndi_session:
        """
        Remove a sync rule from the session's syncgraph.

        Args:
            index: Index of the rule to remove

        Returns:
            self for chaining
        """
        if self._syncgraph is not None:
            self._syncgraph.remove_rule(index)
            self._update_syncgraph_in_db()
        return self

    def _update_syncgraph_in_db(self) -> None:
        """Update the syncgraph document in the database."""
        if self._syncgraph is None or self._database is None:
            return

        old_docs = self.database_search(
            ndi_query("").isa("syncgraph") & (ndi_query("base.session_id") == self.id())
        )
        old_rules = self.database_search(
            ndi_query("").isa("syncrule") & (ndi_query("base.session_id") == self.id())
        )

        # Rebuild the syncgraph so the documents about to be written carry a
        # fresh id, as NDI-matlab's update_syncgraph_in_db does:
        #
        #     newsyncgraph = ndi.time.syncgraph(ndi_session_obj);
        #     for i=1:numel(...rules), newsyncgraph = newsyncgraph.addrule(...)
        #
        # This is not cosmetic. DID retires the id of a document removed from
        # its last branch and refuses to add it again (DID-matlab#55 and the
        # DID-python port), so re-adding the syncgraph under the id just
        # removed above raises. A new object means a new id.
        rebuilt = ndi_time_syncgraph(self)
        for rule in self._syncgraph.rules:
            rebuilt.add_rule(rule)
        self._syncgraph = rebuilt

        # That covers the syncgraph and nothing else. The syncrules are not
        # rebuilt: add_rule appends the object it is handed without cloning it,
        # and syncrule.new_document() uses that object's id. Removing every
        # syncrule document and re-adding documents built from the rules that
        # survived would hand DID ids it has just retired, so the second update
        # of a syncgraph that keeps a rule would raise. Touch only the
        # difference instead -- remove the documents of rules that are actually
        # gone, add the documents of rules that are actually new, and leave the
        # survivors where they are. NDI-matlab#898 / NDI-python#67; the choice
        # among the options there was made in NDI-matlab, which this mirrors.
        rule_ids = {rule.id for rule in self._syncgraph.rules}
        stored_rule_ids = {doc.id for doc in old_rules}
        stale_rule_docs = [doc for doc in old_rules if doc.id not in rule_ids]

        # Delete before adding, matching MATLAB: there the removal of a syncrule
        # document cascades to whatever depends on it, which would include the
        # syncgraph document being written.
        for doc in old_docs:
            self._database.remove(doc)
        for doc in stale_rule_docs:
            self._database.remove(doc)

        # new_document() returns the syncgraph document first and then one
        # document per rule, each carrying that rule's id.
        generated = self._syncgraph.new_document()
        if not generated:
            return
        docs_to_add = [generated[0]] + [
            doc for doc in generated[1:] if doc.id not in stored_rule_ids
        ]

        # Add the whole set in one call, as MATLAB's database_add(newdocs)
        # does. The syncgraph depends on its rules -- adding one at a time
        # validates the syncgraph against a batch that does not yet contain
        # them, which DID rejects as a dangling dependency now that enumerated
        # names like "syncrule_id_1" have their values checked (DID-python#41).
        new_docs = [doc.set_session_id(self.id()) for doc in docs_to_add]
        if new_docs:
            self._database.add_many(new_docs)

    # =========================================================================
    # Ingest Methods
    # =========================================================================

    def ingest(
        self,
        *,
        ShowProgress: bool = True,
        ProgressBar: Any = None,
        ProgressBarTag: str = "",
    ) -> tuple[bool, str]:
        """
        Ingest all raw data and sync info into the database.

        MATLAB equivalent: ndi.session/ingest

        [B,ERRMSG] = INGEST(NDI_SESSION_OBJ, ...)

        The reading of each epoch runs on worker processes when NDI's parallel
        preferences allow it (Parallel.OpenPoolIfNone, Parallel.UseDefault-
        NumberOfWorkers, Parallel.NumberOfWorkers; see ndi.fun.parallelWorkers).
        With the default preferences ingestion is serial. All database writes
        stay serial. Progress is shown with
        ndi.gui.component.ProgressBarWindow: one bar for the session and one for
        each DAQ system as it is ingested; with no display the window is
        silent automatically.

        Args:
            ShowProgress: Show ingestion progress bars.
            ProgressBar: An existing ProgressBarWindow to use. None opens/reuses
                one titled 'NDI Ingest'.
            ProgressBarTag: Tag for the session-level bar. Empty makes a new
                unique id.

        Returns:
            Tuple of (success, error_message)
        """
        from ..daq.system import ndi_daq_system

        errmsg = ""

        # Get all DAQ systems
        daqs = self.daqsystem_load(name="(.*)")
        if daqs is None:
            daqs = []
        elif not isinstance(daqs, list):
            daqs = [daqs]

        progress_bar, bar_tag = None, ""
        if ShowProgress:
            progress_bar, bar_tag = ndi_daq_system.addIngestProgressBar(
                ProgressBar, f"Ingesting session {self.reference}", Tag=ProgressBarTag, Auto=False
            )
        # steps: the syncgraph, each daq system, and the final syncgraph add
        num_steps = len(daqs) + 2

        # Ingest syncgraph
        if self._syncgraph is not None:
            d_syncgraph = self._syncgraph.new_document()
        ndi_daq_system.updateIngestProgressBar(progress_bar, bar_tag, 1 / num_steps)

        # Ingest each DAQ system
        daq_docs = []
        success = True
        for i, daq in enumerate(daqs, start=1):
            try:
                b, docs = daq.ingest(ShowProgress=ShowProgress, ProgressBar=progress_bar)
                daq_docs.append(docs)
                if not b:
                    success = False
                    errmsg = f"Error in DAQ {daq.name}"
            except Exception as e:
                success = False
                errmsg = str(e)
            ndi_daq_system.updateIngestProgressBar(progress_bar, bar_tag, (1 + i) / num_steps)

        if not success:
            # Clean up on failure
            for docs in daq_docs:
                if docs:
                    for doc in docs if isinstance(docs, list) else [docs]:
                        self.database_rm(doc)
            ndi_daq_system.removeIngestProgressBar(progress_bar, bar_tag)
        else:
            # Add syncgraph documents
            if self._syncgraph is not None:
                for doc in d_syncgraph:
                    doc = doc.set_session_id(self.id())
                    self.database_add(doc)
            ndi_daq_system.updateIngestProgressBar(progress_bar, bar_tag, 1.0)

        return success, errmsg

    def get_ingested_docs(self) -> list[ndi_document]:
        """
        Get all documents related to ingested data.

        Returns:
            List of ingested data documents
        """
        q_i1 = ndi_query("").isa("daqreader_mfdaq_epochdata_ingested")
        q_i2 = ndi_query("").isa("daqmetadatareader_epochdata_ingested")
        q_i3 = ndi_query("").isa("epochfiles_ingested")
        q_i4 = ndi_query("").isa("syncrule_mapping")

        return self.database_search(q_i1 | q_i2 | q_i3 | q_i4)

    def is_fully_ingested(self) -> bool:
        """
        Check if the session is fully ingested.

        Returns:
            True if all data has been ingested
        """
        daqs = self.daqsystem_load(name="(.*)")
        if daqs is None:
            return True
        if not isinstance(daqs, list):
            daqs = [daqs]

        for daq in daqs:
            if hasattr(daq, "filenavigator"):
                docs = daq.filenavigator.ingest()
                if docs:
                    return False
        return True

    #: MATLAB's name for this method, which Python renamed to say *fully*.
    isIngested = is_fully_ingested

    def isIngestedInDataset(self) -> bool:
        """
        Check if the session is ingested in a dataset.

        MATLAB equivalent: ``ndi.session/isIngestedInDataset``

        Searches for a ``session_in_a_dataset`` document in the database
        that matches this session's ID and has ``is_linked=0`` (i.e. the
        session was ingested, not merely linked).

        Returns:
            True if the session is ingested in a dataset, False otherwise.
        """
        if self._database is None:
            return False

        q = ndi_query("").isa("session_in_a_dataset") & (
            ndi_query("session_in_a_dataset.session_id") == self.id()
        )
        docs = self._database.search(q)

        for doc in docs:
            props = doc.document_properties
            sia = props.get("session_in_a_dataset", {})
            is_linked = sia.get("is_linked", True)
            if isinstance(is_linked, (int, float)):
                is_linked = bool(is_linked)
            if not is_linked:
                return True

        return False

    #: Snake-case alias; same method, see the class note on naming.
    is_ingested_in_dataset = isIngestedInDataset

    # =========================================================================
    # ndi_probe and ndi_element Methods
    # =========================================================================

    @staticmethod
    def _probe_class_for_type(probe_type: str) -> type:
        """The probe class for a probe type, from ``probetype2object.json``.

        MATLAB builds each new probe with ndi.probe.fun.probestruct2probe,
        which constructs the class the probe type map names. This does the
        same for the types whose class exists here -- so far only the imaging
        types, which map to ``ndi.probe.image``. Every other type still gets
        the base ``ndi_probe``, as before: handing those their mapped class
        (and raising for an unmapped type, as MATLAB does) is the rest of
        probestruct2probe, which is recorded as deferred in
        ``probe/ndi_matlab_python_bridge.yaml``.
        """
        from ..class_registry import get_class
        from ..probe import getProbeTypeMap, ndi_probe

        classname = getProbeTypeMap().get(probe_type, "")
        if classname == "ndi.probe.image":
            cls = get_class(classname)
            if cls is not None:
                return cls
        return ndi_probe

    def getprobes(self, classmatch: str | None = None, **kwargs) -> list[Any]:
        """
        Get all probes in the session.

        Args:
            classmatch: Optional class name to filter by
            **kwargs: Property filters (name, reference, type, subject_id)

        Returns:
            List of ndi_probe objects
        """
        from ..probe import ndi_probe
        from ..subject import ndi_subject

        # Get probe structs from all DAQ systems
        probestructs = []
        devs = self.daqsystem_load(name="(.*)")
        if devs is not None:
            if not isinstance(devs, list):
                devs = [devs]
            for dev in devs:
                if hasattr(dev, "getprobes"):
                    ps = dev.getprobes()
                    if ps:
                        probestructs.extend(ps)

        # Remove duplicates
        seen = set()
        unique_probes = []
        for ps in probestructs:
            key = (ps.get("name", ""), ps.get("reference", 0), ps.get("type", ""))
            if key not in seen:
                seen.add(key)
                unique_probes.append(ps)

        # Get existing probes from database
        existing_docs = self.database_search(
            ndi_query("element.ndi_element_class").contains("probe")
        )

        # Convert existing docs to probe objects. Failures raise, as in
        # daqsystem_load above and as in MATLAB, whose getprobes builds each
        # stored probe with a bare ndi_document2ndi_object call. Swallowing
        # here silently reported a session as having fewer stored probes than
        # it does, and would then re-create the ones it failed to load.
        existing_probes = []
        for doc in existing_docs:
            obj = self._document_to_object(doc)
            if obj is not None:
                existing_probes.append(obj)

        # Create new probe objects for those not in database
        probes = []
        for ps in unique_probes:
            # Check if already in existing_probes
            found = False
            for ep in existing_probes:
                if (
                    ep.name == ps.get("name")
                    and ep.reference == ps.get("reference")
                    and ep.type == ps.get("type")
                ):
                    found = True
                    break
            if not found:
                # Find the probe's subject, or create its document, as the
                # ndi.element constructor does in MATLAB.
                subject_id = ps.get("subject_id", "")
                if subject_id:
                    b, doc_id = ndi_subject.does_subjectstring_match_session_document(
                        self, subject_id, True
                    )
                    if not b:
                        raise ValueError(
                            f"Subject {subject_id!r} of probe {ps.get('name', '')!r} does not "
                            "correspond to a valid document_id entry in the database."
                        )
                    subject_id = doc_id
                probe = self._probe_class_for_type(ps.get("type", ""))(
                    session=self,
                    name=ps.get("name", ""),
                    reference=ps.get("reference", 0),
                    type=ps.get("type", ""),
                    subject_id=subject_id,
                )
                # Persist the element document to the database, matching
                # MATLAB's getprobes behavior (ndi_session_dir.m).
                self.database_add(probe.newdocument())
                probes.append(probe)

        probes.extend(existing_probes)

        # Filter by class
        if classmatch is not None:
            from ..element import ndi_element
            from ..probe import ndi_probe

            _CLASS_LOOKUP = {
                "ndi_probe": ndi_probe,
                "ndi_element": ndi_element,
            }
            cls = _CLASS_LOOKUP.get(classmatch)
            if cls is None:
                raise ValueError(
                    f"Unknown classmatch '{classmatch}'. "
                    f"Valid values: {list(_CLASS_LOOKUP.keys())}"
                )
            probes = [p for p in probes if isinstance(p, cls)]

        # Filter by properties
        if kwargs:
            filtered = []
            for p in probes:
                include = True
                for prop, value in kwargs.items():
                    if hasattr(p, prop):
                        pval = getattr(p, prop)
                        if callable(pval):
                            pval = pval()
                        if isinstance(value, str):
                            include = include and (pval == value)
                        else:
                            include = include and (pval == value)
                    else:
                        include = False
                if include:
                    filtered.append(p)
            probes = filtered

        return probes

    def getelements(self, **kwargs) -> list[Any]:
        """
        Get all elements in the session.

        Args:
            **kwargs: Property filters (e.g., element.name, element.type)

        Returns:
            List of ndi_element objects
        """
        q = ndi_query("").isa("element")

        for field, value in kwargs.items():
            if "reference" in field:
                q = q & (ndi_query(field) == value)
            else:
                q = q & (ndi_query(field) == value)

        docs = self.database_search(q)

        elements = []
        for doc in docs:
            try:
                obj = self._document_to_object(doc)
            except Exception:  # noqa: BLE001 - one bad document must not cost the others
                # Silence here is what kept issue #133 invisible: "ndi.neuron"
                # was in no class registry, so every MATLAB-written neuron
                # raised on reconstruction and this handler dropped it. A user
                # asking a MATLAB-written session for its neurons got [] and no
                # reason. Skipping still beats failing the whole call over one
                # document, but it no longer happens quietly.
                logger.warning(
                    "getelements: dropping element document %s (element.ndi_element_class=%r); "
                    "it could not be reconstructed",
                    _element_doc_id(doc),
                    _element_doc_class(doc),
                    exc_info=True,
                )
                continue
            if obj is not None:
                elements.append(obj)

        return elements

    def findexpobj(self, obj_name: str, obj_classname: str) -> Any | None:
        """
        Search the session for a specific object by name and class.

        MATLAB equivalent: ``ndi.session/findexpobj``

        Examines the DAQ system list and probe list for an object with
        the given *obj_name* and *obj_classname*.

        Args:
            obj_name: Name of the object to find.
            obj_classname: Class name to match (e.g. ``'ndi_probe'``,
                ``'ndi_daq_system'``).

        Returns:
            The matching object, or None if not found.
        """
        # Determine where to search based on classname
        classname_lower = obj_classname.lower()

        # Check DAQ systems
        if "daqsystem" in classname_lower or "daq" in classname_lower:
            obj = self.daqsystem_load(name=self._exact_name_regexp(obj_name))
            if obj is not None:
                if not isinstance(obj, list):
                    obj = [obj]
                for o in obj:
                    if ndi_matlab_classname(o) == ndi_matlab_classname(obj_classname):
                        return o
            return None

        # Check probes
        if "probe" in classname_lower:
            probes = self.getprobes()
            for p in probes:
                p_name = p.name if hasattr(p, "name") else ""
                if (
                    ndi_matlab_classname(p) == ndi_matlab_classname(obj_classname)
                    and p_name == obj_name
                ):
                    return p
            return None

        # Fallback: search probes then DAQ systems
        probes = self.getprobes()
        for p in probes:
            p_name = p.name if hasattr(p, "name") else ""
            if (
                ndi_matlab_classname(p) == ndi_matlab_classname(obj_classname)
                and p_name == obj_name
            ):
                return p

        obj = self.daqsystem_load(name=self._exact_name_regexp(obj_name))
        if obj is not None:
            if not isinstance(obj, list):
                obj = [obj]
            for o in obj:
                if ndi_matlab_classname(o) == ndi_matlab_classname(obj_classname):
                    return o

        return None

    # =========================================================================
    # ndi_document Service Methods
    # =========================================================================

    def newdocument(self, document_type: str = "base", **properties) -> ndi_document:
        """
        Create a new document for this session.

        Args:
            document_type: Type of document to create
            **properties: ndi_document properties

        Returns:
            New ndi_document with session_id set
        """
        # Add session_id to properties
        properties["base.session_id"] = self.id()

        return ndi_document(document_type, **properties)

    def searchquery(self) -> ndi_query:
        """
        Create a query for documents in this session.

        Returns:
            ndi_query matching this session's documents
        """
        return ndi_query("base.session_id") == self.id()

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _docinput2docs(
        self, doc_input: str | ndi_document | list[str | ndi_document]
    ) -> list[ndi_document]:
        """Convert document IDs or Documents to Documents."""
        if not isinstance(doc_input, list):
            doc_input = [doc_input]

        doc_list = []
        for item in doc_input:
            if isinstance(item, ndi_document):
                doc_list.append(item)
            elif isinstance(item, str):
                doc = self._database.read(item) if self._database else None
                if doc is not None:
                    doc_list.append(doc)

        return doc_list

    def _find_all_dependencies(self, document: ndi_document) -> list[ndi_document]:
        """Find all documents that depend on the given document."""
        dependents = []
        if self._database is None:
            return dependents

        # '*' is "any dependency name", as MATLAB's findalldependencies asks.
        # An empty name is not a wildcard in DID's depends_on search.
        q = ndi_query("").depends_on("*", document.id)
        results = self.database_search(q)

        for doc in results:
            dependents.append(doc)
            # Recursively find dependents of dependents
            dependents.extend(self._find_all_dependencies(doc))

        return dependents

    def _document_to_object(self, document: ndi_document) -> Any:
        """
        Convert a document to its corresponding NDI object.

        MATLAB equivalent: ``ndi.database.fun.ndi_document2ndi_object``

        Uses the unified :mod:`ndi.class_registry` to map NDI class
        identifier strings (stored in document properties) to their
        Python implementations.

        Args:
            document: ndi_document to convert

        Returns:
            The NDI object or None
        """
        from ..class_registry import get_class

        # Check document type
        if document.doc_isa("daqsystem"):
            props = document.document_properties
            daq_class_name = ""
            if isinstance(props, dict):
                daq_class_name = props.get("daqsystem", {}).get("ndi_daqsystem_class", "")

            # Default to mfdaq when the class name is missing: most DAQ
            # systems are MFDAQ, and older documents omit it.
            if "mfdaq" in daq_class_name or not daq_class_name:
                from ..daq.system_mfdaq import ndi_daq_system_mfdaq

                return ndi_daq_system_mfdaq(session=self, document=document)

            # Otherwise use the registered class for this name. Falling
            # straight through to the generic ndi_daq_system, as this used to,
            # silently downgraded every non-mfdaq system to the base class --
            # so a document naming e.g. ndi.daq.system.image was built as a
            # plain DAQ system and nothing said so.
            daq_cls = get_class(daq_class_name)
            if daq_cls is None:
                raise ValueError(
                    f"Unknown DAQ system class: {daq_class_name!r}. "
                    "Register it in ndi.class_registry."
                )
            return daq_cls(session=self, document=document)

        if document.doc_isa("element"):
            props = document.document_properties
            element = props.get("element", {}) if isinstance(props, dict) else {}
            ndi_class = element.get("ndi_element_class", "")
            cls = get_class(ndi_class)
            if cls is None:
                raise ValueError(
                    f"Unknown element class: {ndi_class!r}. " f"Register it in ndi.class_registry."
                )
            if ndi_class == "ndi.element" and element.get("type", "") == "neuron":
                # A neuron labelled "ndi.element" was written by a version of
                # NDI-python from before issue #133: ndi_neuron did not
                # override ndi_element_class(), so it stored the base class
                # name. The label is not rewritten here -- guessing a class
                # from element.type would diverge from MATLAB, which builds
                # feval(stored class name) and nothing else -- so the document
                # still loads as a plain ndi_element, without readtimeseries.
                # Saying so is the difference between stale data a user can
                # act on and data that is silently the wrong kind.
                logger.warning(
                    "Element document %s has element.type 'neuron' but "
                    "element.ndi_element_class 'ndi.element'; it was probably written by "
                    "NDI-python before the ndi_neuron class-name fix (issue #133). It loads "
                    "as a plain ndi_element and has no readtimeseries. Rewrite the document "
                    "with an ndi_neuron to restore it.",
                    _element_doc_id(document),
                )
            return cls(session=self, document=document)

        if document.doc_isa("syncgraph"):
            return ndi_time_syncgraph(session=self, document=document)

        return None

    # =========================================================================
    # Abstract Methods
    # =========================================================================

    @abstractmethod
    def getpath(self) -> Path | None:
        """
        Return the storage path of the session.

        Returns:
            Path to session storage, or None if not applicable
        """
        pass

    @abstractmethod
    def creator_args(self) -> list[Any]:
        """
        Return arguments needed to recreate the session.

        Returns:
            List of arguments for the constructor
        """
        pass

    # =========================================================================
    # Comparison Methods
    # =========================================================================

    def __eq__(self, other: Any) -> bool:
        """Check equality by identifier."""
        if not isinstance(other, ndi_session):
            return False
        return self.id() == other.id()

    def __hash__(self) -> int:
        """Hash by identifier."""
        return hash(self._identifier)

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(reference='{self._reference}', id='{self._identifier}')"
