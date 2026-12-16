"""
ndi.dataset - Multi-session dataset container.

A ndi_dataset manages multiple sessions, either linked (by reference) or
ingested (copied into the dataset's own database). Datasets have their
own session for storing dataset-level documents and metadata.

MATLAB equivalents:
    ndi.dataset      -> ndi_dataset (base class)
    ndi.dataset.dir  -> ndi_dataset_dir (directory-backed subclass)
"""

from __future__ import annotations

import copy
import logging
import shutil
from pathlib import Path
from typing import Any

from ..document import ndi_document
from ..query import ndi_query
from ..util.classname import ndi_matlab_classname, ndi_python_classname

logger = logging.getLogger(__name__)


# ============================================================================
# ndi_dataset base class  (mirrors MATLAB ndi.dataset)
# ============================================================================


class ndi_dataset:
    """
    Multi-session dataset container (base class).

    MATLAB equivalent: ndi.dataset

    A ndi_dataset aggregates multiple sessions for cross-session analysis.
    Sessions can be:
    - **Linked**: Referenced by path/id, data stays in original location
    - **Ingested**: Documents copied into the dataset's own database

    The ``session`` attribute is set by the subclass (e.g. ndi_dataset_dir).

    Attributes:
        reference: Human-readable dataset reference name (from session)

    CROSS-LANGUAGE NAMING
    Methods that mirror MATLAB keep MATLAB's exact name, and each also has a
    snake_case alias bound to the same function -- ``isIngestedInDataset`` and
    ``is_ingested_in_dataset`` are one method under two names. Neither
    audience should have to remember which spelling a given method happens to
    carry: a script ported from MATLAB keeps working, and Python code can read
    idiomatically.

    """

    def __init__(self) -> None:
        self._session: Any = None
        self._session_info: list[dict[str, Any]] = []
        self._session_array: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Properties delegated to the internal session
    # ------------------------------------------------------------------

    @property
    def reference(self) -> str:
        """Get the dataset reference name.

        MATLAB equivalent: ``ndi_dataset_obj.session.reference``
        """
        if self._session is None:
            return ""
        return self._session.reference

    @property
    def cloud_client(self) -> Any:
        """Get/set the cloud client for on-demand file fetching."""
        return self._session.cloud_client

    @cloud_client.setter
    def cloud_client(self, value: Any) -> None:
        self._session.cloud_client = value

    def id(self) -> str:
        """Get the unique dataset identifier.

        MATLAB equivalent: ``ndi_dataset_obj.session.id()``
        """
        return self._session.id()

    def getpath(self) -> Path:
        """Get the dataset directory path.

        MATLAB equivalent: ``ndi_dataset_obj.session.getpath()``
        """
        return self._session.getpath()

    # =========================================================================
    # ndi_session Management
    # =========================================================================

    def add_linked_session(self, session: Any) -> ndi_dataset:
        """
        Link an ndi.session to this dataset without ingesting.

        MATLAB equivalent: ``ndi.dataset/add_linked_session``

        Args:
            session: ndi_session object to link

        Returns:
            self for chaining

        Raises:
            ValueError: If the session is already part of this dataset
        """
        if not self._session_array:
            self.build_session_info()

        existing = self._find_session_in_info(session.id())
        if existing is not None:
            raise ValueError(
                f"ndi_session with id {session.id()} is already part of " f"dataset {self.id()}."
            )

        session_info_here = self._make_session_info(session, is_linked=True)
        new_doc = self.addSessionInfoToDataset(self, session_info_here)
        session_info_here["session_doc_in_dataset_id"] = new_doc.id

        self._session_info.append(session_info_here)
        self._session_array.append({"session_id": session.id(), "session": session})

        return self

    def add_ingested_session(self, session: Any, *, reference_in_place: bool = True) -> ndi_dataset:
        """
        Ingest a session into this dataset by copying documents.

        MATLAB equivalent: ``ndi.dataset/add_ingested_session``

        Args:
            session: ndi_session object to ingest
            reference_in_place: If True (the default), each of the session's
                local files is copied directly from its location in the
                source session into the dataset, without first staging a
                second copy in a temp directory -- so the operation does not
                transiently need 2x the session's disk space. Set to False to
                force the old staged copy. See
                :meth:`_copy_session_documents`.

        Returns:
            self for chaining

        Raises:
            ValueError: If the session is already part of this dataset
            ValueError: If the session is not fully ingested
        """
        if not self._session_array:
            self.build_session_info()

        existing = self._find_session_in_info(session.id())
        if existing is not None:
            raise ValueError(
                f"ndi_session with id {session.id()} is already part of " f"dataset {self.id()}."
            )

        if hasattr(session, "is_fully_ingested") and not session.is_fully_ingested():
            raise ValueError(
                f"ndi_session with id {session.id()} and reference "
                f"{session.reference} is not yet fully ingested. "
                f"It must be fully ingested before it can be added "
                f"in ingested form to a dataset."
            )

        self._copy_session_documents(session, reference_in_place=reference_in_place)

        session_info_here = self._make_session_info(session, is_linked=False)
        # For ingested sessions, clear the path arg (matches MATLAB kludge)
        session_info_here["session_creator_input2"] = ""

        new_doc = self.addSessionInfoToDataset(self, session_info_here)
        session_info_here["session_doc_in_dataset_id"] = new_doc.id

        self._session_info.append(session_info_here)
        self._session_array.append({"session_id": session.id(), "session": None})

        return self

    def unlink_session(
        self,
        session_id: str,
        are_you_sure: bool = False,
    ) -> ndi_dataset:
        """
        Unlink a linked session from this dataset.

        MATLAB equivalent: ``ndi.dataset/unlink_session``

        Args:
            session_id: ID of the session to unlink
            are_you_sure: Must be True to proceed

        Returns:
            self for chaining

        Raises:
            ValueError: If not confirmed, session not found, or session is ingested
        """
        if not are_you_sure:
            raise ValueError("Must set are_you_sure=True to unlink a session.")

        if not self._session_info:
            self.build_session_info()

        match = self._find_session_in_info(session_id)
        if match is None:
            raise ValueError(
                f"ndi_session with ID {session_id} not found in " f"dataset {self.id()}."
            )

        if not match.get("is_linked", False):
            raise ValueError(
                f"ndi_session with ID {session_id} is an INGESTED session, "
                f"not a linked session. Cannot unlink. Use "
                f"deleteIngestedSession() instead."
            )

        self.removeSessionInfoFromDataset(self, session_id)
        self.build_session_info()

        return self

    def convertLinkedSessionToIngested(
        self,
        session_id: str,
        are_you_sure: bool = False,
        *,
        reference_in_place: bool = True,
    ) -> ndi_dataset:
        """
        Convert a linked session in this dataset into an ingested one.

        MATLAB equivalent: ``ndi.dataset/convertLinkedSessionToIngested``

        Copies the session's documents *and* its binary files into the
        dataset, so the dataset no longer depends on the original session
        path. The session must already be fully ingested itself: a linked
        session that still reads from raw acquisition files has nothing to
        copy, and MATLAB refuses the same case (``dataset.m:433``).

        DISK SPACE
        The copy leaves two copies of the session's files in existence -- the
        session's own and the dataset's -- which is where MATLAB's "requires
        approximately 2x the disk space" note comes from. MATLAB checks
        nothing and can therefore stop half way, leaving the dataset holding
        some of the session's documents under a ``session_in_a_dataset``
        record that still says ``linked``. This checks first and refuses
        cleanly instead, which is a deliberate addition rather than a port.

        Args:
            session_id: ID of the linked session to convert.
            are_you_sure: Must be True to proceed. MATLAB additionally offers
                ``askUserToConfirm``, which puts up a dialog; there is no
                dialog here, so this flag is the whole gate.
            reference_in_place: If True (the default), the session's local
                files are copied directly into the dataset rather than being
                staged into a temp directory first, avoiding the transient 2x
                disk-space requirement described above. Set to False to force
                the old staged copy. See :meth:`_copy_session_documents`.

        Returns:
            self for chaining.

        Raises:
            ValueError: If not confirmed, if the session is not in the
                dataset, if it is already ingested rather than linked, if it
                cannot be opened, or if it is not itself fully ingested.
            NotImplementedError: If the session is not directory-backed.
            OSError: If the dataset's filesystem has too little free space to
                hold the copy.
        """
        from ..session.dir import ndi_session_dir

        if not self._session_info:
            self.build_session_info()

        # Step 1: find the session and verify it is linked
        match = self._find_session_in_info(session_id)
        if match is None:
            raise ValueError(f"ndi_session with ID {session_id} not found in dataset {self.id()}.")

        is_linked = match.get("is_linked", False)
        if isinstance(is_linked, (int, float)):
            is_linked = bool(is_linked)
        if not is_linked:
            raise ValueError(
                f"ndi_session with ID {session_id} is already an INGESTED session, "
                f"not a linked session."
            )

        # Step 2: open it and verify it is fully ingested
        session = self.open_session(session_id)
        if session is None:
            raise ValueError(
                f"ndi_session with ID {session_id} is listed in dataset {self.id()} "
                f"but could not be opened, so there is nothing to copy. The linked "
                f"session's path may have moved."
            )

        if not session.isIngested():
            raise ValueError(
                f"ndi_session with ID {session_id} and reference {session.reference} "
                f"is not yet fully ingested. Call ingest() on the session before "
                f"converting it."
            )

        # Step 3: only directory-backed sessions can be copied
        if not isinstance(session, ndi_session_dir):
            raise NotImplementedError(
                f"Not smart enough to convert linked sessions of type "
                f"{type(session).__name__} yet."
            )

        # Step 4: confirm
        if not are_you_sure:
            raise ValueError(
                "Must set are_you_sure=True to convert a linked session to an "
                "ingested one. This copies all of the session's data into the "
                "dataset."
            )

        # Step 5: refuse a copy the disk cannot hold, BEFORE writing anything
        self._require_space_for_session(session)

        # Step 6: copy every document and its files into the dataset. No
        # duplicate check: the session is deliberately already listed here,
        # as a linked one. MATLAB passes skipDuplicateCheck for the same
        # reason (dataset.m:462).
        self._copy_session_documents(session, reference_in_place=reference_in_place)

        # Step 7: replace the linked record with an ingested one
        self.removeSessionInfoFromDataset(self, session_id)

        session_info_here = self._make_session_info(session, is_linked=False)
        # Clear the stored path so open_session reads from the dataset from
        # now on -- the point of the conversion.
        session_info_here["session_creator_input2"] = ""
        new_doc = self.addSessionInfoToDataset(self, session_info_here)
        session_info_here["session_doc_in_dataset_id"] = new_doc.id

        # Step 8: rebuild in-memory state
        self.build_session_info()

        return self

    #: Snake-case alias; same method, see the class note on naming.
    convert_linked_session_to_ingested = convertLinkedSessionToIngested

    def isIngested(self) -> bool:
        """
        Is every session in this dataset ingested?

        MATLAB equivalent: ``ndi.dataset/isIngested``

        Note this is the DATASET method, not ``ndi.session/isIngested``. The
        session one asks whether one session's raw data has been ingested;
        this one asks whether the dataset is self-contained, which is the
        precondition ``ndi.cloud.uploadDataset`` refuses to skip
        (``uploadDataset.m:53``).

        A dataset with no sessions is ingested -- MATLAB says so explicitly
        (``dataset.m:241-247``) and it is easy to get backwards.

        A session that is listed but cannot be opened counts as NOT ingested,
        and is logged. MATLAB has no such case to handle because its
        ``open_session`` raises; here it returns None, and answering True for
        a session nobody can read would let an unusable dataset upload.

        Returns:
            True if all sessions are ingested (or there are none).
        """
        if not self._session_info:
            self.build_session_info()

        if not self._session_info:
            return True

        for info in self._session_info:
            session_id = info.get("session_id", "")
            session = self.open_session(session_id)
            if session is None:
                logger.warning(
                    "isIngested: session %s is listed in dataset %s but could not be "
                    "opened; treating the dataset as not fully ingested",
                    session_id,
                    self.id(),
                )
                return False
            if not session.isIngested():
                return False

        return True

    #: Snake-case alias; same method, see the class note on naming.
    is_ingested = isIngested

    def is_in_cloud(self) -> tuple[bool, str]:
        """
        Is this dataset linked to a dataset on NDI Cloud?

        MATLAB equivalent: ``ndi.dataset/isInCloud``

        A dataset counts as "in the cloud" when its database holds a
        ``dataset_remote`` document, which is written locally the first time
        the dataset is uploaded.

        This is a purely LOCAL check. It performs no network communication,
        so it does not verify that the remote dataset still exists or is up
        to date, and it does not open the dataset's linked sessions -- the
        ``dataset_remote`` document lives in the dataset's own database
        because its ``base.session_id`` is the dataset id. That is what makes
        it cheap enough to call while listing every dataset in a tree.

        Returns:
            ``(in_cloud, cloud_dataset_id)``. The id is the remote NDI Cloud
            dataset id when ``in_cloud`` is True, and ``""`` otherwise. If
            more than one ``dataset_remote`` document is present -- a
            misconfiguration -- the first id is returned rather than raising,
            so a status check never throws.
        """
        if self._session is None:
            return False, ""

        docs = self._session.database_search(ndi_query("").isa("dataset_remote"))
        if not docs:
            return False, ""

        remote = docs[0].document_properties.get("dataset_remote", {})
        return True, str(remote.get("dataset_id", "") or "")

    def open_session(self, session_id: str) -> Any | None:
        """
        Open a session by its ID.

        MATLAB equivalent: ``ndi.dataset/open_session``

        Args:
            session_id: ndi_session identifier

        Returns:
            ndi_session object, or None if not found
        """
        if not self._session_array:
            self.build_session_info()

        # Find in session_array
        match_idx = None
        for i, sa in enumerate(self._session_array):
            if sa["session_id"] == session_id:
                match_idx = i
                break

        if match_idx is None:
            return None

        # Already open?
        if self._session_array[match_idx]["session"] is not None:
            return self._session_array[match_idx]["session"]

        # Find matching info
        info_idx = None
        for i, si in enumerate(self._session_info):
            if si["session_id"] == session_id:
                info_idx = i
                break

        if info_idx is None:
            return None

        info = self._session_info[info_idx]
        is_linked = info.get("is_linked", False)
        if isinstance(is_linked, (int, float)):
            is_linked = bool(is_linked)

        # For ingested sessions, use the dataset path
        path_arg = info.get("session_creator_input2", "")
        if not is_linked:
            path_arg = str(self.getpath())

        session = self._recreate_session(info, path_arg, session_id)
        if session is not None:
            # Propagate cloud client from dataset to session
            if hasattr(self, "cloud_client") and self.cloud_client is not None:
                session.cloud_client = self.cloud_client
            self._session_array[match_idx]["session"] = session

        return session

    def session_list(
        self,
    ) -> tuple[list[str], list[str], list[str], str]:
        """
        List all sessions in this dataset.

        MATLAB equivalent: ``ndi.dataset/session_list``

        Returns:
            A tuple of (ref_list, id_list, session_doc_ids, dataset_session_doc_id):
                - ref_list: List of session reference strings
                - id_list: List of session ID strings
                - session_doc_ids: List of document IDs for the
                  session_in_a_dataset documents
                - dataset_session_doc_id: ndi_document ID of the dataset's
                  own session document (empty string if not found)
        """
        if not self._session_info:
            self.build_session_info()

        ref_list = [si.get("session_reference", "") for si in self._session_info]
        id_list = [si.get("session_id", "") for si in self._session_info]
        session_doc_ids = [si.get("session_doc_in_dataset_id", "") for si in self._session_info]

        dataset_session_doc_id = ""
        q_ds = ndi_query("").isa("session") & (ndi_query("base.session_id") == self.id())
        ds_docs = self._session.database_search(q_ds)
        if len(ds_docs) == 1:
            dataset_session_doc_id = ds_docs[0].id
        elif len(ds_docs) > 1:
            raise ValueError("More than 1 session document for the dataset session found.")

        return ref_list, id_list, session_doc_ids, dataset_session_doc_id

    # =========================================================================
    # ndi_database Operations (delegated to internal session)
    # =========================================================================

    def database_add(
        self,
        document: ndi_document | list[ndi_document],
        *,
        restore_deleted_id: bool = False,
    ) -> ndi_dataset:
        """Add document(s) to the dataset database.

        MATLAB equivalent: ``ndi.dataset/database_add``

        ``restore_deleted_id`` allows a document whose id was previously
        deleted to be added again; use it only when restoring that same
        document, e.g. from the cloud (NDI-matlab#1238). MATLAB's
        ``'RestoreDeletedId'``.

        Routes documents to the appropriate session based on their
        ``base.session_id``. Documents whose session_id matches the
        dataset's id go through the session's database_add (which
        handles binary files etc.). Others are added directly.
        """
        if isinstance(document, list):
            docs = document
        else:
            docs = [document]

        from ..session import empty_id

        ds_id = self.id()
        for doc in docs:
            sid = doc.session_id
            if not sid or sid == empty_id() or sid == ds_id:
                # Belongs to the dataset's own session
                self._session.database_add(doc, restore_deleted_id=restore_deleted_id)
            else:
                # Belongs to another session - add directly to database
                self._session._database.add(doc, restore_deleted_id=restore_deleted_id)
        return self

    def database_rm(
        self,
        doc_or_id: ndi_document | str | list,
        error_if_not_found: bool = False,
    ) -> ndi_dataset:
        """Remove document(s) from the dataset database.

        MATLAB equivalent: ``ndi.dataset/database_rm``
        """
        if isinstance(doc_or_id, list):
            for item in doc_or_id:
                self._session.database_rm(item, error_if_not_found)
        else:
            self._session.database_rm(doc_or_id, error_if_not_found)
        return self

    def database_search(self, query: ndi_query) -> list[ndi_document]:
        """Search the dataset database and all linked sessions.

        MATLAB equivalent: ``ndi.dataset/database_search``

        Searches the session's database directly (not filtered by
        session_id), then also searches linked sessions.
        """
        if self._session._database is None:
            results: list[ndi_document] = []
        else:
            results = list(self._session._database.search(query))

        # Also search linked sessions
        self._open_linked_sessions()
        for i, si in enumerate(self._session_info):
            if si.get("is_linked", False):
                sa = self._session_array[i] if i < len(self._session_array) else None
                if sa and sa.get("session") is not None:
                    try:
                        linked_results = sa["session"].database_search(query)
                        results.extend(linked_results)
                    except Exception:
                        pass

        return results

    def database_openbinarydoc(
        self,
        doc_or_id: Any,
        filename: str,
    ) -> Any:
        """Open a binary document file.

        MATLAB equivalent: ``ndi.dataset/database_openbinarydoc``

        Resolves the doc's owning session (the dataset's internal
        session or one of its linked/ingested member sessions) and
        delegates to that session, mirroring MATLAB's dispatch. A
        member-session doc cannot be opened through the internal
        session's database driver -- the file lives inside the member
        session's own store -- so without this dispatch such an open
        raises FileNotFoundError even when the file is really there.
        """
        session = self._session_for_doc(doc_or_id)
        return session.database_openbinarydoc(doc_or_id, filename)

    def database_existbinarydoc(
        self,
        doc_or_id: Any,
        filename: str,
    ) -> tuple[bool, Path | None]:
        """
        Check if a binary document file exists.

        MATLAB equivalent: ``ndi.dataset/database_existbinarydoc``

        Args:
            doc_or_id: ndi_document or document ID.
            filename: Name of the binary file.

        Returns:
            Tuple of (exists, file_path).
        """
        session = self._session_for_doc(doc_or_id)
        return session.database_existbinarydoc(doc_or_id, filename)

    def _session_for_doc(self, doc_or_id: Any) -> Any:
        """Return the session that owns *doc_or_id*.

        For an ndi_document the base.session_id is authoritative. For a
        raw id string we look the doc up in every linked/ingested
        session's database in turn. If the resolved session_id is not
        the dataset's own, we open (or reuse) that session and return
        it; otherwise we return the dataset's internal session. On any
        failure to resolve (unknown session, no doc found, session
        won't open) we fall back to the internal session, matching
        MATLAB's try/catch fall-through in +ndi/dataset.m:database_openbinarydoc.
        """
        session_id = self._doc_session_id(doc_or_id)
        if session_id and session_id != self.id():
            try:
                owner = self.open_session(session_id)
            except Exception:  # noqa: BLE001 - fall back like MATLAB does
                owner = None
            if owner is not None:
                return owner
        return self._session

    def _doc_session_id(self, doc_or_id: Any) -> str:
        """Look up *doc_or_id*'s owning session_id, or return '' when unknown.

        An ndi_document carries base.session_id directly. For a raw id
        string we search the dataset's own database first, then each
        linked/ingested member session's database until we find a
        matching document.
        """
        if isinstance(doc_or_id, ndi_document):
            return doc_or_id.session_id
        doc_id = str(doc_or_id)
        if self._session._database is not None:
            doc = self._session._database.read(doc_id)
            if doc is not None:
                return doc.session_id
        self._open_linked_sessions()
        for i, si in enumerate(self._session_info):
            if not si.get("is_linked", False):
                continue
            if i >= len(self._session_array):
                continue
            member = self._session_array[i].get("session")
            if member is None or getattr(member, "_database", None) is None:
                continue
            try:
                doc = member._database.read(doc_id)
            except Exception:  # noqa: BLE001 - keep trying other sessions
                continue
            if doc is not None:
                return doc.session_id
        return ""

    def database_closebinarydoc(self, fid: Any) -> None:
        """Close a binary document file."""
        self._session.database_closebinarydoc(fid)

    # =========================================================================
    # Ingested ndi_session Management
    # =========================================================================

    def deleteIngestedSession(
        self,
        session_id: str,
        are_you_sure: bool = False,
    ) -> ndi_dataset:
        """
        Delete an ingested session and all its documents.

        MATLAB equivalent: ``ndi.dataset/deleteIngestedSession``
        """
        if not are_you_sure:
            raise ValueError("Must set are_you_sure=True to delete session data")

        if not self._session_info:
            self.build_session_info()

        match = self._find_session_in_info(session_id)
        if match is None:
            raise ValueError(f"ndi_session {session_id} not found in dataset.")

        if match.get("is_linked", False):
            raise ValueError(
                f"ndi_session {session_id} is a linked session, not an "
                f"ingested one. Use unlink_session() instead."
            )

        # Remove all documents with base.session_id == session_id
        q_docs = ndi_query("base.session_id") == session_id
        docs_to_delete = self.database_search(q_docs)

        # Remove the session_in_a_dataset doc
        doc_id = match.get("session_doc_in_dataset_id", "")
        if doc_id:
            self._session.database_rm(doc_id)

        # Remove other docs
        for doc in docs_to_delete:
            try:
                self._session.database_rm(doc)
            except Exception as exc:
                logger.warning("Failed to remove document %s: %s", doc.id, exc)

        self.build_session_info()

        return self

    #: Snake-case alias; same method, see the class note on naming.
    delete_ingested_session = deleteIngestedSession

    def document_session(self, document: ndi_document) -> Any | None:
        """Find which session a document belongs to.

        MATLAB equivalent: ``ndi.dataset/document_session``
        """
        session_id = document.session_id
        if session_id:
            return self.open_session(session_id)
        return None

    # =========================================================================
    # ndi_session info management (mirrors MATLAB build_session_info)
    # =========================================================================

    def build_session_info(self) -> None:
        """Build the session info data structures.

        MATLAB equivalent: ``ndi.dataset/build_session_info`` (protected)

        Reads ``session_in_a_dataset`` documents from the database and
        populates ``_session_info`` and ``_session_array``.
        """
        # Check for legacy dataset_session_info docs and repair
        q_legacy = ndi_query("").isa("dataset_session_info") & (
            ndi_query("base.session_id") == self.id()
        )
        legacy_docs = self._session.database_search(q_legacy)
        if legacy_docs:
            self.repairDatasetSessionInfo(self, legacy_docs)

        # Find session_in_a_dataset docs belonging to this dataset
        q = ndi_query("").isa("session_in_a_dataset") & (ndi_query("base.session_id") == self.id())
        info_docs = self._session.database_search(q)

        self._session_info = []
        for doc in info_docs:
            props = doc.document_properties.get("session_in_a_dataset", {})
            info = dict(props)
            info["session_doc_in_dataset_id"] = doc.id
            self._session_info.append(info)

        # Build session_array (sessions opened lazily)
        self._session_array = []
        for si in self._session_info:
            self._session_array.append(
                {
                    "session_id": si.get("session_id", ""),
                    "session": None,
                }
            )

    # =========================================================================
    # Static methods (mirrors MATLAB ndi.dataset static methods)
    # =========================================================================

    @staticmethod
    def repairDatasetSessionInfo(
        dataset_obj: ndi_dataset,
        docs: list[ndi_document],
    ) -> list[ndi_document]:
        """Repair legacy dataset_session_info into session_in_a_dataset docs.

        MATLAB equivalent: ``ndi.dataset.repairDatasetSessionInfo``
        """
        new_docs: list[ndi_document] = []
        if not docs:
            return new_docs

        if len(docs) > 1:
            raise ValueError(
                f"Found too many dataset session info documents ({len(docs)}) "
                f"for dataset {dataset_obj.id()}."
            )

        doc = docs[0]
        current_dataset_id = doc.document_properties.get("base", {}).get("session_id", "")
        dsi = doc.document_properties.get("dataset_session_info", {})
        info_list = dsi.get("dataset_session_info", [])
        if isinstance(info_list, dict):
            info_list = [info_list]

        fields = [
            "session_id",
            "session_reference",
            "is_linked",
            "session_creator",
            "session_creator_input1",
            "session_creator_input2",
            "session_creator_input3",
            "session_creator_input4",
            "session_creator_input5",
            "session_creator_input6",
        ]

        for s in info_list:
            props = {}
            for f in fields:
                val = s.get(f, "")
                if f == "is_linked" and val == "":
                    val = False
                props[f"session_in_a_dataset.{f}"] = val

            new_doc = ndi_document("session_in_a_dataset", **props)
            new_doc = new_doc.set_session_id(current_dataset_id)
            new_docs.append(new_doc)

        # Apply: add new docs, remove old
        if new_docs:
            for nd in new_docs:
                dataset_obj._session.database_add(nd)
        dataset_obj._session.database_rm(doc)

        return new_docs

    #: Snake-case alias; same method, see the class note on naming.
    repair_dataset_session_info = repairDatasetSessionInfo

    @staticmethod
    def addSessionInfoToDataset(
        dataset_obj: ndi_dataset,
        session_info: dict[str, Any],
    ) -> ndi_document:
        """Add a session_in_a_dataset document to the dataset.

        MATLAB equivalent: ``ndi.dataset.addSessionInfoToDataset``
        """
        props = {}
        for key, val in session_info.items():
            if key != "session_doc_in_dataset_id":
                props[f"session_in_a_dataset.{key}"] = val

        new_doc = ndi_document("session_in_a_dataset", **props)
        new_doc = new_doc.set_session_id(dataset_obj.id())
        dataset_obj._session.database_add(new_doc)
        return new_doc

    #: Snake-case alias; same method, see the class note on naming.
    add_session_info_to_dataset = addSessionInfoToDataset

    @staticmethod
    def removeSessionInfoFromDataset(
        dataset_obj: ndi_dataset,
        session_id: str,
    ) -> None:
        """Remove session_in_a_dataset document(s) for a given session ID.

        MATLAB equivalent: ``ndi.dataset.removeSessionInfoFromDataset``
        """
        q = (ndi_query("session_in_a_dataset.session_id") == session_id) & (
            ndi_query("base.session_id") == dataset_obj.id()
        )
        docs = dataset_obj._session.database_search(q)
        for doc in docs:
            dataset_obj._session.database_rm(doc)

    #: Snake-case alias; same method, see the class note on naming.
    remove_session_info_from_dataset = removeSessionInfoFromDataset

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    def _copy_session_documents(self, session: Any, *, reference_in_place: bool = True) -> None:
        """Copy every document in SESSION, with its files, into this dataset.

        Shared by :meth:`add_ingested_session` and
        :meth:`convertLinkedSessionToIngested`, which differ only in what they
        check beforehand and what session record they write afterwards. The
        copy itself is one operation and belongs in one place; MATLAB reaches
        the same arrangement through the static ``copySessionToDataset``.

        Documents are added straight through ``_database.add()`` rather than
        ``session.database_add()``: the latter enforces
        ``session_id == self._session.id()``, but an ingested document keeps
        its ORIGINAL session_id, which is how the dataset can still say which
        session each document came from.

        FILE HANDLING mirrors ``ndi.database.fun.extract_docs_files``'
        ``ReferenceInPlace`` option:

        * *reference_in_place* True (the default): each document's file
          locations are pointed at the source session's own ingested copies
          (``delete_original=0``) via :meth:`_relocate_files_to_source`, so
          ``_database.add`` copies each file exactly once, directly from the
          source into the dataset. Nothing is staged in a temp directory, so
          the ingest does not transiently need 2x the session's disk space.
        * *reference_in_place* False: the session's files are first copied
          into a temp directory by
          :func:`~ndi.database_fun.extract_doc_files`, then added and the temp
          directory removed. This is the old 2x-disk behavior, kept for
          callers who explicitly want copies staged.

        Raises:
            RuntimeError: If any document could not be added, listing the
                failures. A partial copy is reported, never passed off as a
                success.
        """
        staged_dir = ""
        if reference_in_place:
            # DID ingests the document's files as part of the add, so the
            # locations it is handed have to be reachable. A document read
            # back from the source session still names the path the file was
            # ingested FROM, and add_file defaults delete_original to true, so
            # that path is usually gone by now. Point each location at the
            # source session's ingested copy before handing the document over.
            prepared = [
                self._relocate_files_to_source(session, doc)
                for doc in session.database_search(ndi_query("").isa("base"))
            ]
        else:
            from ..database_fun import extract_doc_files

            prepared, staged_dir = extract_doc_files(session, reference_in_place=False)

        # The documents are added one at a time, and the database refuses a
        # document whose dependency it does not hold yet. A search returns
        # them in no particular order, so put each one after the documents
        # it depends on. (MATLAB adds them in one call, where a dependency
        # may also be among the documents being added.)
        prepared = self._dependencies_first(prepared)

        try:
            ingestion_failures: list[tuple[str, str]] = []
            for doc in prepared:
                try:
                    self._session._database.add(doc)
                except FileExistsError:
                    pass  # Re-ingestion duplicates are expected
                except Exception as exc:  # noqa: BLE001 - collected and re-raised below
                    doc_id = ndi_dataset_dir._get_doc_id(doc)
                    ingestion_failures.append((doc_id, str(exc)))
        finally:
            if staged_dir:
                import shutil

                shutil.rmtree(staged_dir, ignore_errors=True)

        if ingestion_failures:
            failure_details = "\n".join(
                f"  - {doc_id}: {err}" for doc_id, err in ingestion_failures[:20]
            )
            extra = (
                f"\n  ... and {len(ingestion_failures) - 20} more"
                if len(ingestion_failures) > 20
                else ""
            )
            raise RuntimeError(
                f"Failed to add {len(ingestion_failures)} of {len(prepared)} "
                f"documents during session ingestion:\n{failure_details}{extra}"
            )

    def _require_space_for_session(self, session: Any) -> None:
        """Refuse the copy if this dataset's filesystem cannot hold it.

        The bytes about to be duplicated are the session's ingested files,
        which DID keeps in one directory; measuring that directory measures
        the copy. Documents themselves are rows in SQLite and are negligible
        beside their binaries.

        A check that cannot be made is not a check that failed: if the
        session's file directory cannot be located or measured, the copy goes
        ahead and DID reports whatever actually breaks. The point is to catch
        the knowable case -- a copy that plainly does not fit -- before the
        first document is written, not to add a new way to refuse work.

        Raises:
            OSError: If the free space is known and is smaller than the copy.
        """
        needed = self._session_file_bytes(session)
        if needed is None or needed == 0:
            return

        try:
            free = shutil.disk_usage(str(self.getpath())).free
        except OSError as exc:
            logger.debug("Could not determine free space for %s: %s", self.getpath(), exc)
            return

        if needed > free:
            raise OSError(
                f"Not enough free space to copy session {session.id()} into dataset "
                f"{self.id()}: the session's files are {needed} bytes and "
                f"{self.getpath()} has {free} bytes free. The copy would leave the "
                f"dataset holding part of the session, so nothing was written. Free "
                f"up space and try again."
            )

    @staticmethod
    def _session_file_bytes(session: Any) -> int | None:
        """Total bytes of SESSION's ingested files, or None if unmeasurable."""
        database = getattr(session, "_database", None)
        if database is None:
            return None
        try:
            binary_path = Path(database.binary_path)
        except Exception:  # noqa: BLE001 - an unmeasurable session is not an error
            return None
        if not binary_path.is_dir():
            return None

        total = 0
        for entry in binary_path.rglob("*"):
            try:
                if entry.is_file():
                    total += entry.stat().st_size
            except OSError:
                # A file that vanished or cannot be stat'ed mid-walk only
                # makes the estimate low; it is not worth failing over.
                continue
        return total

    def _find_session_in_info(self, session_id: str) -> dict[str, Any] | None:
        """Find session info entry by session_id."""
        for si in self._session_info:
            if si.get("session_id", "") == session_id:
                return si
        return None

    @staticmethod
    def _make_session_info(session: Any, is_linked: bool) -> dict[str, Any]:
        """Build a session_info dict from a session object."""
        creator_args = session.creator_args() if hasattr(session, "creator_args") else []
        info: dict[str, Any] = {
            "session_id": session.id(),
            "session_reference": session.reference,
            "is_linked": is_linked,
            "session_creator": ndi_matlab_classname(session),
        }
        for i in range(1, 7):
            key = f"session_creator_input{i}"
            info[key] = str(creator_args[i - 1]) if i <= len(creator_args) else ""
        return info

    def _recreate_session(
        self,
        info: dict[str, Any],
        path_arg: str,
        session_id: str,
    ) -> Any | None:
        """Recreate a session from stored creator args."""
        creator = ndi_python_classname(info.get("session_creator", ""))

        if creator == "ndi_session_dir":
            from ..session.dir import ndi_session_dir

            ref = info.get("session_creator_input1", "")
            if ref and path_arg:
                try:
                    return ndi_session_dir(ref, path_arg, session_id=session_id)
                except Exception:
                    pass
            elif path_arg:
                try:
                    return ndi_session_dir(path_arg)
                except Exception:
                    pass

        return None

    def _relocate_files_to_source(self, source_session: Any, doc: ndi_document) -> ndi_document:
        """Rewrite a document's file locations to the source session's copies.

        The two records of where a file lives disagree once it has been
        ingested: DID's ``files`` table knows the ingested copy, while the
        stored document JSON still names the original the file came from.
        Copying a document between databases hands over the JSON, so the
        destination would try to ingest from a path that no longer exists.

        Ask the source database where the file actually is and write that in.
        Locations that cannot be resolved are left alone -- a remote
        ``ndic://`` location is still perfectly good, and DID will retrieve it
        through the cloud handler.

        ``delete_original`` is cleared on the way through: the "original" is
        now the source session's own ingested copy, and ingesting into the
        dataset must not empty the session it came from.
        """
        if source_session is None or getattr(source_session, "_database", None) is None:
            return doc

        props = copy.deepcopy(doc.document_properties)
        files = props.get("files")
        if not isinstance(files, dict):
            return doc

        file_info = files.get("file_info")
        if isinstance(file_info, dict):
            file_info = [file_info]
        if not isinstance(file_info, list):
            return doc

        changed = False
        for fi in file_info:
            if not isinstance(fi, dict):
                continue
            name = fi.get("name", "")
            if not name:
                continue
            try:
                found, resolved = source_session._database.exist_binary(doc.id, name)
            except (FileNotFoundError, ValueError, KeyError, AttributeError):
                # The source cannot say where this file is: no such document,
                # no such file slot, or a database that does not answer the
                # question. Leave the location as the document has it and let
                # the destination's own ingest report the failure against the
                # real path -- swallowing everything here would also hide, say,
                # a database error worth surfacing.
                continue
            if not found or resolved is None:
                continue

            locations = fi.get("locations")
            was_dict = isinstance(locations, dict)
            loc_list = [locations] if was_dict else locations
            if not isinstance(loc_list, list):
                continue
            for loc in loc_list:
                if not isinstance(loc, dict):
                    continue
                loc["location"] = str(resolved)
                loc["location_type"] = "file"
                loc["ingest"] = 1
                loc["delete_original"] = 0
                changed = True

        if not changed:
            return doc
        return ndi_document(props)

    def _open_linked_sessions(self) -> None:
        """Ensure all linked sessions are open and cached.

        MATLAB equivalent: ``ndi.dataset/open_linked_sessions`` (protected)
        """
        if not self._session_info:
            self.build_session_info()

        for i, si in enumerate(self._session_info):
            is_linked = si.get("is_linked", False)
            if isinstance(is_linked, (int, float)):
                is_linked = bool(is_linked)
            if is_linked:
                if i < len(self._session_array) and self._session_array[i]["session"] is None:
                    self.open_session(si["session_id"])

    # =========================================================================
    # Representation
    # =========================================================================

    def __repr__(self) -> str:
        """String representation."""
        refs, _ids, _doc_ids, _ds_doc_id = self.session_list()
        return f"ndi_dataset('{self.reference}', sessions={len(refs)})"


# ============================================================================
# ndi_dataset_dir  (mirrors MATLAB ndi.dataset.dir)
# ============================================================================


class ndi_dataset_dir(ndi_dataset):
    """
    Directory-backed dataset.

    MATLAB equivalent: ndi.dataset.dir

    Creates or opens a dataset at a local directory path. The session
    database lives in ``<path>/.ndi/``.

    The constructor supports three calling conventions (mirroring MATLAB):

    1. ``ndi_dataset_dir(path)``             — open existing dataset
    2. ``ndi_dataset_dir(reference, path)``  — create / open with reference
    3. ``ndi_dataset_dir(reference, path, documents=docs)`` — create from
       pre-loaded documents (used by ``downloadDataset``)

    Example:
        >>> dataset = ndi_dataset_dir('/path/to/dataset')
        >>> dataset = ndi_dataset_dir('my_experiment', '/path/to/dataset')
    """

    def __init__(
        self,
        reference_or_path: str | Path,
        path_or_ref: str | Path | None = None,
        *,
        reference: str | None = None,
        documents: list[ndi_document] | None = None,
    ):
        """
        Create or open a directory-based ndi_dataset.

        Supports multiple calling conventions:

        - ``ndi_dataset_dir(path)``                      — open existing
        - ``ndi_dataset_dir(reference, path)``            — MATLAB style
        - ``ndi_dataset_dir(path, reference='name')``     — keyword style

        Args:
            reference_or_path: Either the dataset reference or path
            path_or_ref: Optional second positional arg (path or reference)
            reference: Keyword-only reference override
            documents: Optional list of pre-loaded ndi_document objects.
                When provided, documents are bulk-inserted and the
                session is configured from them (hidden argument,
                used by downloadDataset).
        """
        from ..session.dir import ndi_session_dir

        super().__init__()

        # Determine reference and path from arguments.
        # MATLAB convention: dir(reference, path_name)
        # Old Python convention: ndi_dataset(path, reference)
        # We support both by detecting whether the second arg is a path.
        if path_or_ref is None:
            # 1-arg form: ndi_dataset_dir(path)
            self._path = Path(reference_or_path)
            ref = reference or ""
        elif isinstance(path_or_ref, Path) or (
            isinstance(path_or_ref, str) and ("/" in path_or_ref or "\\" in path_or_ref)
        ):
            # MATLAB-style: ndi_dataset_dir(reference, path)
            ref = str(reference_or_path) if reference_or_path else ""
            self._path = Path(path_or_ref)
        else:
            # Old Python-style: ndi_dataset_dir(path, "reference_string")
            self._path = Path(reference_or_path)
            ref = str(path_or_ref)

        # Keyword reference overrides positional
        if reference is not None:
            ref = reference

        if documents is None or not documents:
            # A plain session directory is not a dataset. Without this, opening
            # one as a dataset succeeds -- it falls back to the session's own
            # document -- and then setObjectTypeMarker below relabels the
            # directory 'dataset', so the mistake is written to disk and the
            # next open inherits it. MATLAB guards both of its public forms the
            # same way; the hidden documents= form builds a new dataset from a
            # download and is exempt there too.
            self._must_not_be_session(self._path)

        self._path.mkdir(parents=True, exist_ok=True)

        # Track documents that failed to add (list of (doc_id, reason) tuples).
        # Callers (e.g. downloadDataset) can inspect this after construction.
        self.add_doc_failures: list[tuple[str, str]] = []
        # Set when the single batch add failed; the reason the set as a whole
        # was rejected, as distinct from the per-document fallout after it.
        self.add_batch_failure: str | None = None

        if documents is not None and documents:
            # Hidden 3rd argument: create from pre-loaded documents.
            # Mirrors MATLAB ndi.dataset.dir(reference, path_name, docs).
            dataset_session_id = self._dataset_session_id_from_docs(documents)
            # Create session with forced ID so docs can be inserted
            self._session = ndi_session_dir(
                ref or "temp",
                self._path,
                session_id=dataset_session_id,
            )
            # Add the whole set in one call, as MATLAB does
            # (ndi.dataset.dir(reference, path_name, docs) -> add_docs(docs)).
            # This is not just fewer round trips: did.database.validate_docs
            # checks each dependency against "the superset of document ids
            # already in the database and those in this batch, so a batch may
            # depend on itself". Adding one at a time shrinks that batch to a
            # single document, so any document referring to one later in the
            # list is judged to have a dangling dependency.
            #
            # A batch add is atomic, so on failure it falls back to per-document
            # adds to find out which ones are bad -- add_doc_failures has to
            # name them, not just report that something went wrong.
            #
            # Schema validation is skipped (validate=False), as MATLAB does
            # (NDI-matlab#1240): these documents come from an existing dataset,
            # e.g. one downloaded from NDI Cloud, and were validated when they
            # were first added. Validating them again is slow for large
            # datasets and unnecessary.
            try:
                self._session._database.add_many(documents, validate=False)
            except Exception as batch_exc:
                # The batch is validated as a unit, so one bad document takes
                # the whole set down. Record *that* reason first: it is the
                # root cause, and the per-document pass below cannot recover
                # it once the batch has been abandoned.
                self.add_batch_failure = str(batch_exc)
                self.add_doc_failures.append(("<batch>", str(batch_exc)))
                for doc in documents:
                    try:
                        self._session._database.add(doc, validate=False)
                    except Exception as exc:
                        doc_id = self._get_doc_id(doc)
                        self.add_doc_failures.append((doc_id, str(exc)))
            # Re-create session without forced ID (reads from database)
            self._session = ndi_session_dir(ref or "temp", self._path)
        elif path_or_ref is None and not ref:
            # 1-arg form: try opening existing, or create with dir name as reference
            try:
                self._session = ndi_session_dir(self._path)
            except ValueError:
                self._session = ndi_session_dir(self._path.name, self._path)
        else:
            # 2-arg form
            self._session = ndi_session_dir(ref or self._path.name, self._path)

        # Mark the directory as a dataset. The underlying session sits at the
        # same path and marks it 'session' on construction, so a dataset has to
        # correct that -- an empty dataset has no bookkeeping documents for
        # updateObjectTypeMarker to recognise it by. MATLAB's ndi.dataset.dir
        # constructor does the same. See #73.
        self._session.setObjectTypeMarker("dataset")

        # ndi_session discovery: find the correct session ID and reference
        # from documents in the database. Mirrors the MATLAB
        # ndi.dataset.dir constructor logic.
        self._discover_correct_session(ref)

        # Build session info from session_in_a_dataset documents
        # Also discovers sessions from session-type documents (for
        # datasets that don't yet have session_in_a_dataset tracking).
        self._ensure_session_tracking()

    @property
    def path(self) -> Path:
        """The directory this dataset lives in.

        MATLAB counterpart: ``ndi.dataset.dir``'s public ``path`` property
        (``GetAccess=public, SetAccess=protected``), declared since the class
        was written.

        Public because callers reopen an object at its own path without
        knowing which class it is -- ``ndi.gui.app.genepyramid``'s tile
        fetcher builds a per-thread handle from ``getattr(obj, "path", None)``
        and ``ndi.session.dir`` answers it. While this was ``_path`` only, a
        dataset gave that fetcher nothing to reopen, and the failure surfaced
        three layers away as "Cannot fetch 'tile.bin_262' from thread
        ThreadPoolExecutor-1_0" rather than as a missing attribute. See #295.

        Read-only, matching MATLAB's protected setter: the path is fixed when
        the dataset is opened. ``_path`` stays the internal name.
        """
        return self._path

    @staticmethod
    def _must_not_be_session(path: Path) -> None:
        """Raise if *path* holds a standalone session rather than a dataset.

        MATLAB equivalent: ``ndi.dataset.dir.mustNotBeSession``.

        Reads the fast on-disk marker rather than opening the directory:

        ``'dataset'``
            Allowed -- this is one.
        ``'none'``
            Allowed -- not an NDI directory yet, so a dataset can be made here.
        ``'session'``
            Rejected.
        ``'unknown'``
            A legacy NDI directory whose type was never recorded. A *marked*
            session would be caught, but an unmarked one would slip through and
            be mislabelled, so the directory is investigated first: opening it
            once as a session runs ``updateObjectTypeMarker``, which looks for
            the dataset bookkeeping documents (``session_in_a_dataset``, or the
            legacy ``dataset_session_info``) and records what it finds. The
            recorded type is then re-read.

        Fundamental limitation, the same one MATLAB documents: an empty dataset
        stores no bookkeeping documents, so on disk it is indistinguishable
        from a plain session. An empty *legacy* dataset -- made empty before
        markers existed and not opened since -- is therefore recorded as a
        session and rejected here; open it once with
        :class:`~ndi.session.dir.ndi_session_dir` to record its type. Empty
        datasets made since are marked 'dataset' at construction and are
        unaffected.

        Raises:
            ValueError: if the directory holds a session.
        """
        from ..session.dir import ndi_session_dir

        directory_type = ndi_session_dir.directorytype(path)
        if directory_type == "unknown":
            # Migrate the marker by opening it once, then re-read. If it cannot
            # be opened to be investigated, stay lenient and allow it.
            try:
                ndi_session_dir(path)
                directory_type = ndi_session_dir.directorytype(path)
            except Exception:
                directory_type = "unknown"
        if directory_type == "session":
            raise ValueError(
                f"The directory '{path}' holds an ndi.session, not an ndi.dataset. "
                "Open it with ndi.session.dir instead."
            )

    @staticmethod
    def exists(path: str | Path) -> bool:
        """Is there an ndi_dataset at *path*?

        MATLAB equivalent: ``ndi.dataset.dir.exists``.

        Determined from the marker that
        :meth:`~ndi.session.dir.ndi_session_dir.directorytype` reads, so the
        directory is not opened. False for a plain session, for a non-NDI
        directory, and for a legacy NDI directory whose type has not been
        recorded yet -- open such a directory once to record it.
        """
        from ..session.dir import ndi_session_dir

        return ndi_session_dir.directorytype(path) == "dataset"

    def _discover_correct_session(self, initial_reference: str) -> None:
        """Find the correct session ID and reference from database documents.

        Mirrors the MATLAB ndi.dataset.dir constructor logic that searches
        for dataset_session_info → session_in_a_dataset → session documents
        to determine the correct session ID and reference.
        """
        from ..session.dir import ndi_session_dir

        correct_session_id = ""

        # 1. Check for legacy dataset_session_info docs
        dsi_docs = self.database_search(ndi_query("").isa("dataset_session_info"))
        if dsi_docs:
            correct_session_id = (
                dsi_docs[0].document_properties.get("base", {}).get("session_id", "")
            )
        else:
            # 2. Check for session_in_a_dataset docs
            sia_docs = self.database_search(ndi_query("").isa("session_in_a_dataset"))
            if sia_docs:
                correct_session_id = (
                    sia_docs[0].document_properties.get("base", {}).get("session_id", "")
                )
            else:
                # 3. Check for a single session doc
                session_docs = self.database_search(ndi_query("").isa("session"))
                if len(session_docs) == 1:
                    correct_session_id = (
                        session_docs[0].document_properties.get("base", {}).get("session_id", "")
                    )

        if correct_session_id:
            # Find the session document with this ID
            q = ndi_query("").isa("session") & (ndi_query("base.session_id") == correct_session_id)
            candidate_docs = self.database_search(q)
            if len(candidate_docs) == 1:
                ref = candidate_docs[0].document_properties.get("session", {}).get("reference", "")
                sid = candidate_docs[0].document_properties.get("base", {}).get("session_id", "")
                # Re-create session with the correct reference and ID
                self._session = ndi_session_dir(ref, self._path, session_id=sid)

        # Repair legacy dataset_session_info if found
        if dsi_docs:
            dsi_docs2 = self.database_search(ndi_query("").isa("dataset_session_info"))
            if dsi_docs2:
                self.repairDatasetSessionInfo(self, dsi_docs2)

    def _ensure_session_tracking(self) -> None:
        """Ensure all sessions in the database have session_in_a_dataset tracking.

        For datasets that have session documents but no session_in_a_dataset
        tracking records (e.g. freshly created datasets or datasets where
        sessions were added outside the normal flow), this method creates
        the missing tracking records.
        """
        if self._session._database is None:
            return

        # Find already-tracked session IDs
        q_tracked = ndi_query("").isa("session_in_a_dataset") & (
            ndi_query("base.session_id") == self.id()
        )
        tracked_docs = self._session.database_search(q_tracked)
        tracked_ids: set[str] = set()
        for doc in tracked_docs:
            props = doc.document_properties.get("session_in_a_dataset", {})
            sid = props.get("session_id", "")
            if sid:
                tracked_ids.add(sid)

        # Find session documents in the database
        q_session = ndi_query("").isa("session")
        session_docs = list(self._session._database.search(q_session))

        ds_session_id = self._session.id()

        for sdoc in session_docs:
            props = sdoc.document_properties
            sid = props.get("base", {}).get("session_id", "")
            if not sid or sid == ds_session_id or sid in tracked_ids:
                continue
            ref = props.get("session", {}).get("reference", "")
            tracking_doc = ndi_document(
                "session_in_a_dataset",
                **{
                    "session_in_a_dataset.session_id": sid,
                    "session_in_a_dataset.session_reference": ref,
                    "session_in_a_dataset.is_linked": False,
                    "session_in_a_dataset.session_creator": "ndi_session_dir",
                },
            )
            tracking_doc = tracking_doc.set_session_id(ds_session_id)
            try:
                self._session.database_add(tracking_doc)
                tracked_ids.add(sid)
            except Exception:
                logger.debug("Could not register session %s: skipping", sid)

    @staticmethod
    def dataset_erase(ndi_dataset_dir_obj: ndi_dataset_dir, areyousure: str = "no") -> None:
        """
        Delete the entire dataset database folder.

        MATLAB equivalent: ``ndi.dataset.dir.dataset_erase``

        Use with care. If *areyousure* is ``'yes'`` the ``.ndi``
        directory inside the dataset path will be permanently removed.

        Args:
            ndi_dataset_dir_obj: The ndi_dataset_dir instance to erase.
            areyousure: Must be ``'yes'`` to proceed.
        """
        import shutil

        if areyousure.lower() == "yes":
            ndi_dir = ndi_dataset_dir_obj.getpath() / ".ndi"
            if ndi_dir.exists():
                shutil.rmtree(ndi_dir)
        else:
            logger.info(
                "Not erasing dataset directory folder because "
                "user did not indicate they are sure."
            )

    @staticmethod
    def _dependencies_first(documents: list[Any]) -> list[Any]:
        """DOCUMENTS reordered so each comes after those it depends on.

        Only dependencies on other documents of the list count; a dependency
        on a document outside it (or an empty one) does not constrain the
        order. Documents that do not constrain each other keep their order.
        Documents in a dependency cycle cannot be ordered and are left at the
        end, in their original order, for the database to report.
        """
        ids = [ndi_dataset_dir._get_doc_id(doc) for doc in documents]
        index_of = {doc_id: i for i, doc_id in enumerate(ids)}

        def needs(doc: Any) -> set[int]:
            props = getattr(doc, "document_properties", doc)
            depends_on = props.get("depends_on", []) if isinstance(props, dict) else []
            if isinstance(depends_on, dict):
                depends_on = [depends_on]
            wanted: set[int] = set()
            for dependency in depends_on or []:
                value = dependency.get("value") if isinstance(dependency, dict) else None
                if isinstance(value, str) and value in index_of:
                    wanted.add(index_of[value])
            return wanted

        waiting = {i: needs(doc) - {i} for i, doc in enumerate(documents)}
        ordered: list[int] = []
        placed: set[int] = set()
        while waiting:
            ready = [i for i, wanted in waiting.items() if wanted <= placed]
            if not ready:
                ordered.extend(waiting)  # a cycle: leave the rest as they were
                break
            for i in ready:
                ordered.append(i)
                placed.add(i)
                del waiting[i]
        return [documents[i] for i in ordered]

    @staticmethod
    def _get_doc_id(doc: Any) -> str:
        """Best-effort extraction of a document ID for error reporting."""
        doc_id = getattr(doc, "id", None)
        if doc_id:
            return str(doc_id)
        props = getattr(doc, "document_properties", doc)
        if isinstance(props, dict):
            return props.get("base", {}).get("id", "<unknown>")
        return "<unknown>"

    @staticmethod
    def _dataset_session_id_from_docs(documents: list[ndi_document]) -> str:
        """Extract the dataset session ID from a list of documents.

        MATLAB equivalent: ``ndi.cloud.sync.internal.datasetSessionIdFromDocs``

        Looks for ``session_in_a_dataset`` or ``dataset_session_info``
        documents first.  Falls back to finding the most common session_id.
        """
        # Try session_in_a_dataset docs first
        for doc in documents:
            props = doc.document_properties if hasattr(doc, "document_properties") else {}
            if not isinstance(props, dict):
                continue
            doc_class = props.get("document_class", {})
            class_name = ""
            if isinstance(doc_class, dict):
                class_name = doc_class.get("class_name", "")
            elif isinstance(doc_class, list) and doc_class:
                class_name = doc_class[-1].get("class_name", "")
            if class_name in ("session_in_a_dataset", "dataset_session_info"):
                sid = props.get("base", {}).get("session_id", "")
                if sid:
                    return sid

        # Fallback: most common session_id
        from collections import Counter

        session_ids: list[str] = []
        for doc in documents:
            props = doc.document_properties if hasattr(doc, "document_properties") else {}
            if isinstance(props, dict):
                sid = props.get("base", {}).get("session_id", "")
                if sid:
                    session_ids.append(sid)

        if session_ids:
            counts = Counter(session_ids)
            return counts.most_common(1)[0][0]

        return ""

    def __repr__(self) -> str:
        """String representation."""
        refs, _ids, _doc_ids, _ds_doc_id = self.session_list()
        return f"ndi_dataset('{self.reference}', sessions={len(refs)})"
