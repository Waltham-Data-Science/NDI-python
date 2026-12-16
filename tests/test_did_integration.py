"""NDI-python against the DID-python it actually installs.

DID-python grew a real document-vs-schema validator in August 2026
(``did.validate``), and ``did.database.add_docs`` runs it by default.  Nothing
in NDI-python asked for that; it arrived with the pinned dependency.  Two
consequences are pinned here:

* NDI's ``$NDI...PATH`` placeholders have to be registered with DID or *every*
  document add fails.  MATLAB has always registered them
  (``ndi.common.PathConstants.updateDIDConstants``); Python did not.
* Documents NDI itself creates now have to satisfy their own schemas.  The
  bundled definitions that do not are listed, with reasons, rather than
  discovered one at a time by whoever next adds one.
"""

from __future__ import annotations

import warnings
from pathlib import Path, PurePosixPath

import pytest

from ndi import ndi_ido, ndi_query
from ndi.common import (
    _DID_PLACEHOLDERS,
    ndi_common_PathConstants,
    updateDIDConstants,
)
from ndi.document import ndi_document

# ---------------------------------------------------------------------------
# $PATH placeholder registration
# ---------------------------------------------------------------------------

#: ndicalc-vis-matlab is a runtime dependency, so CI always has a calculator
#: package; `python -m ndi check` fails without one. A local environment
#: built without it still runs everything else here.
needs_calc_package = pytest.mark.skipif(
    not ndi_common_PathConstants.CalcDoc,
    reason="no calculator package (ndicalc-vis-matlab) is installed",
)


def _expected_placeholders():
    """All four, less the calculator two when there is nothing to register.

    MATLAB leaves an empty CalcDoc / CalcDocSchema unregistered too.
    """
    if ndi_common_PathConstants.CalcDoc:
        return _DID_PLACEHOLDERS
    return ("$NDISCHEMAPATH", "$NDIDOCUMENTPATH")


class TestDIDPathConstants:
    """ndi.common registers NDI's placeholders with did.common.PathConstants."""

    def test_all_placeholders_registered_on_import(self):
        from did.common import PathConstants

        for key in _expected_placeholders():
            assert key in PathConstants.DEFINITIONS, f"{key} not registered with DID"

    def test_placeholders_resolve_to_real_directories(self):
        from did.common import PathConstants

        for key in _expected_placeholders():
            value = PathConstants.DEFINITIONS[key]
            # The calculator placeholders hold a list, as MATLAB's cell does.
            targets = value if isinstance(value, list) else [value]
            assert targets, f"{key} is registered with no directories"
            for target in map(Path, map(str, targets)):
                assert target.is_dir(), f"{key} -> {target} is not a directory"

    def test_document_and_schema_placeholders_point_where_ndi_keeps_them(self):
        from did.common import PathConstants

        definitions = PathConstants.DEFINITIONS
        assert Path(definitions["$NDIDOCUMENTPATH"]) == Path(
            str(ndi_common_PathConstants.DOCUMENT_PATH)
        )
        assert Path(definitions["$NDISCHEMAPATH"]) == Path(
            str(ndi_common_PathConstants.SCHEMA_PATH)
        )

    @needs_calc_package
    def test_calc_placeholders_hold_the_calc_lists(self):
        """$NDICALC*PATH are lists of calculator folders, as in MATLAB.

        MATLAB registers ndi.common.PathConstants.CalcDoc / CalcDocSchema --
        cell arrays, one entry per calculator toolbox -- and so does this.
        They used to alias NDI's own two folders, because ndi_install.py
        copied the calculator trees into NDI-python's; nothing is copied now.
        """
        from did.common import PathConstants

        definitions = PathConstants.DEFINITIONS
        assert definitions["$NDICALCDOCUMENTPATH"] == [
            str(p) for p in ndi_common_PathConstants.CalcDoc
        ]
        assert definitions["$NDICALCSCHEMAPATH"] == [
            str(p) for p in ndi_common_PathConstants.CalcDocSchema
        ]

    @needs_calc_package
    def test_did_resolves_a_calc_definition_through_its_placeholder(self):
        """DID walks a list value, so a calculator superclass resolves."""
        from did.validate import resolve_definition_path

        path = resolve_definition_path("$NDICALCDOCUMENTPATH/vision/contrast_tuning.json")
        assert path is not None
        assert Path(path).name == "contrast_tuning.json"

    def test_registration_does_not_clobber_an_existing_entry(self):
        """MATLAB only fills in keys that are absent; so does this."""
        from did.common import PathConstants

        definitions = PathConstants.DEFINITIONS
        original = definitions["$NDIDOCUMENTPATH"]
        definitions["$NDIDOCUMENTPATH"] = "/somewhere/an/embedder/chose"
        try:
            updateDIDConstants()
            assert definitions["$NDIDOCUMENTPATH"] == "/somewhere/an/embedder/chose"
            updateDIDConstants(force=True)
            assert definitions["$NDIDOCUMENTPATH"] == original
        finally:
            definitions["$NDIDOCUMENTPATH"] = original

    def test_did_resolves_an_ndi_schema_through_the_placeholder(self):
        """The failure this all exists to prevent, at its source."""
        from did.validate import get_document_schema

        schema = get_document_schema("$NDISCHEMAPATH/session.json")
        assert schema["classname"] == "session"


# ---------------------------------------------------------------------------
# Documents NDI creates survive the round trip
# ---------------------------------------------------------------------------


class TestValidatedAdd:
    """add_docs validates now; NDI's own documents must pass."""

    def test_session_document_can_be_added(self, tmp_path):
        from ndi.session.dir import ndi_session_dir

        session_dir = tmp_path / "session"
        session_dir.mkdir()
        session = ndi_session_dir("validated_add", session_dir)
        doc = session.newdocument("base")
        session.database_add(doc)
        assert session.database_search(ndi_query("base.id") == doc.id)

    def test_a_document_that_lies_about_its_class_is_rejected(self):
        """The gate is real: a document with no property_list_name fails."""
        import tempfile

        from did.document import Document
        from did.implementations.sqlitedb import SQLiteDB
        from did.validate import ValidationError

        with tempfile.TemporaryDirectory() as tmp:
            db = SQLiteDB(str(Path(tmp) / "did.sqlite"))
            try:
                db.add_branch("a", "")
                props = {
                    "document_class": {"class_name": "base", "superclasses": []},
                    "base": {
                        "id": ndi_ido().id,
                        "session_id": "",
                        "name": "n",
                        "datestamp": "2026-01-01T00:00:00.000Z",
                    },
                }
                with pytest.raises(ValidationError):
                    db.add_docs([Document(props)], "a")
            finally:
                # Release the SQLite handle before the tempdir exits: on
                # Windows the open connection keeps a file lock that would
                # make the ``TemporaryDirectory`` cleanup raise (issue #274).
                db.close()


# ---------------------------------------------------------------------------
# Which bundled definitions do not validate, and why
# ---------------------------------------------------------------------------

#: Document types whose *blank* form does not satisfy its own schema, mapped to
#: the DID error identifier each raises.  Every entry is a defect in the shared
#: ``ndi_common`` JSON -- NDI-matlab and NDI-python carry the same bytes -- not
#: something NDI-python introduced, and every one is reported upstream in
#: docs/developer_notes/DEPENDENCY_DRIFT_2026-08.md.  Two groups:
#:
#: * ``ValidationField*`` -- the blank template seeds a value its own schema
#:   rejects: ``""`` where a ``double`` is declared, ``[]`` where a matrix
#:   schema declares dimensions.  Same family as the open ``t0_t1``
#:   orientation question, and it needs one answer for the whole family:
#:   either the templates carry schema-valid defaults, or the schemas allow
#:   empty (a fourth ``parameters`` entry).
#: * ``PropertyFieldMissing`` -- the five vhlab_voltage2firingrate schemas are
#:   JSON-Schema draft-2019-09 documents, not DID schema documents.  They have
#:   never been ported to the DID schema format.
#:
#: A type that starts validating must be deleted from this list; the test says
#: so by name.  A type that stops validating fails the test.
KNOWN_UNVALIDATABLE_DEFINITIONS = {
    "apps/vhlab_voltage2firingrate/binnedspikeratevm": "DID:Database:PropertyFieldMissing",
    "apps/vhlab_voltage2firingrate/vmneuralresponseresiduals": "DID:Database:PropertyFieldMissing",
    "apps/vhlab_voltage2firingrate/vmspikefilteringparameters": "DID:Database:PropertyFieldMissing",
    "apps/vhlab_voltage2firingrate/vmspikefit": "DID:Database:PropertyFieldMissing",
    "apps/vhlab_voltage2firingrate/vmspikesummary": "DID:Database:PropertyFieldMissing",
    "data/binaryseries_parameters": "DID:Database:ValidationFieldInteger",
    "data/generic_file": "DID:Database:ValidationFieldDouble",
    "data/image": "DID:Database:ValidationFieldMatrix",
    "data/imageStack": "DID:Database:ValidationFieldMatrix",
    "data/imageStack_parameters": "DID:Database:ValidationFieldMatrix",
    "data/ngrid": "DID:Database:ValidationFieldInteger",
    "data/ontologyImage": "DID:Database:ValidationFieldInteger",
    # Its blank decimation vectors are [], which reads as 0x0 against a
    # schema shape of [1 NaN] -- the same thing epochclocktimes below is
    # listed for, and pyraview inherits epochclocktimes. Copied byte for byte
    # from NDI-matlab, so it is recorded rather than edited: a definition that
    # differed between the ports would be worse than one that fails its own
    # schema in both.
    "data/pyraview": "DID:Database:ValidationFieldMatrix",
    # Its blank template reads n_vertices=0 against a schema that
    # requires 3 or more (and vertices_x / vertices_y are empty vectors
    # against a schema shape of [NaN, 1]). The real document is written
    # by ndi.fun.doc_gene.makeROI which populates n_vertices before any
    # add, so this is the usual blank-template pattern -- same reason
    # data/binaryseries_parameters and demoNDI are listed above.
    "data/spatialGeneExpressionROI": "DID:Database:ValidationFieldInteger",
    "demoNDI": "DID:Database:ValidationFieldInteger",
    "demoNDISeries": "DID:Database:ValidationFieldInteger",
    "demoNDISeriesMixed": "DID:Database:ValidationFieldInteger",
    "epochclocktimes": "DID:Database:ValidationFieldMatrix",
    "mock/demoNDIMock": "DID:Database:ValidationFieldInteger",
    "session_in_a_dataset": "DID:Database:ValidationFieldDouble",
}

#: The same, for definitions the ndicalc-vis-matlab package supplies (found
#: through ndi_common_PathConstants.CalcDoc). Kept separate because they belong
#: to that repository, not this one. Both were named by NDI-matlab's own sweep
#: (854a658) before this repo could see them.
KNOWN_UNVALIDATABLE_FROM_DEPENDENCIES = {
    # Inherits ngrid, which its schema omits.
    "neuro/hartley_reverse_correlation": "DID:Database:ValidationSuperClasses",
    "neuro/reverse_correlation": "DID:Database:ValidationFieldInteger",
    # NDIcalc-vis-matlab 93a1fe7 (merged in VH-Lab/NDIcalc-vis-matlab#109,
    # 2026-11-13) made it inherit ngrid to store every bootstrap fit; it
    # fails with ngrid's own blank-template error (data/ngrid, above).
    "vision/speed_tuning_bootstrap": "DID:Database:ValidationFieldInteger",
    # NDIcalc-vis-matlab 33c0b86 (2026-12-09) added this type for the stored
    # orientation / direction bootstrap fits of the Li et al. 2008 dataset.
    # It inherits ngrid in the same way, and fails in the same way.
    "vision/orientation_direction_tuning_bootstrap": "DID:Database:ValidationFieldInteger",
}

#: Files that are not valid JSON and cannot be fixed from this repository.
#: stimloopsplitter_calc_schema.json is missing the opening quote of a value
#: (line 5), so stimloopsplitter_calc ships with no loadable schema in either
#: language. Broken at NDIcalc-vis-matlab's only tag (v0.9.0) *and* at its
#: default-branch head, so no pin bump fixes it -- it needs a one-character
#: change upstream. Quarantined, not suppressed: the test below fails if the
#: file ever parses, so the entry cannot rot.
KNOWN_BAD_UPSTREAM_JSON = {
    "schema_documents/calc/stimloopsplitter_calc_schema.json",
}

#: A blank template legitimately leaves required dependencies empty -- the
#: document that fills them in is the one that gets stored -- so these two
#: identifiers say nothing about the definition's structure.
_BLANK_TEMPLATE_IDENTIFIERS = frozenset(
    {"DID:Database:ValidationDependEmpty", "DID:Database:ValidationDependency"}
)


def _loads_as_matlab_reads(text):
    """``json.loads`` as MATLAB reads it: bare ``Inf`` / ``-Inf`` allowed.

    MATLAB's ``jsondecode`` accepts those tokens and definition files use them
    (``"parameters": [-Inf,Inf,0]`` for a double with no bounds). DID does the
    widening in ``did.validate.loads_matlab_json`` (VH-Lab/DID-python#40); this
    calls it so the gate measures the files by the same rule the reader uses.
    """
    from did.validate import loads_matlab_json

    return loads_matlab_json(text)


def _ndi_common_roots():
    """NDI's own ndi_common folder, then each calculator package's."""
    roots = [Path(str(ndi_common_PathConstants.COMMON_FOLDER))]
    for folder in ndi_common_PathConstants.CalcDoc:
        if folder.parent not in roots:
            roots.append(folder.parent)
    return roots


def _bundled_document_types():
    roots = [Path(str(ndi_common_PathConstants.DOCUMENT_PATH))]
    roots += list(ndi_common_PathConstants.CalcDoc)
    for root in roots:
        yield from _document_types_under(root)


def _document_types_under(root):
    for path in sorted(root.rglob("*.json")):
        try:
            raw = _loads_as_matlab_reads(path.read_text())
        except ValueError:
            continue
        document_class = raw.get("document_class")
        if not isinstance(document_class, dict) or not document_class.get("validation"):
            continue
        # KNOWN_UNVALIDATABLE_DEFINITIONS is stored in POSIX form, so the
        # discovered relative path is normalised to match on Windows too.
        rel_posix = PurePosixPath(*path.relative_to(root).parts).as_posix()
        yield rel_posix.removesuffix(".json"), path


def _bind_the_files_it_declares(props):
    """Give a blank template a binding for every file name it declares.

    A definition is a TEMPLATE: it names the files a stored document must
    carry and binds none of them, because the document that binds them is
    the one that gets stored.  Since VH-Lab/DID-python#86 the validator says
    so -- ``DID:Database:ValidationFiles``, "declared in the file_list ...
    but no file is bound to that name" -- and says it FIRST, ahead of the
    field checks, so seven definitions started reporting that instead of
    whatever is actually wrong with them.

    That is the right answer about a document and the wrong question here.
    This gate asks about the DEFINITION's structure, and asks it of a blank
    one; an unbound file is a property of the blank, exactly as an unfilled
    dependency is (see ``_BLANK_TEMPLATE_IDENTIFIERS``).  So bind the
    declared names first -- the same fix the fixtures elsewhere in this
    suite took -- and let validation reach the questions the lists below
    record.  Skipping the identifier instead would have hidden those: five
    of the seven are listed for a field error that is still there.

    A name ending in ``#`` is a file SERIES, matched by ``is_filename_match``
    as the stem followed by digits, so it is bound under its first member's
    name.  Locations are ``https://`` URLs because ``can_find_one_file`` does
    no network I/O and does not pre-check a non-local location: nothing here
    touches the filesystem.
    """
    file_list = [str(n) for n in (props.get("files") or {}).get("file_list") or []]
    if not file_list:
        return
    props["files"]["file_info"] = [
        {
            "name": f"{name[:-1]}1" if name.endswith("#") else name,
            "locations": [{"location": "https://example.invalid/placeholder"}],
        }
        for name in file_list
    ]


def _structural_failure(doc_type):
    """Validate a blank document of ``doc_type``; return an error id or None."""
    from did.validate import ValidationError, get_document_schema, validate_doc_vs_schema

    doc = ndi_document(doc_type)
    props = doc.document_properties
    doc_id = props["base"]["id"]
    session_id = ndi_ido().id
    props["base"]["session_id"] = session_id
    _bind_the_files_it_declares(props)
    try:
        schema = get_document_schema(props["document_class"]["validation"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            validate_doc_vs_schema(props, schema, [doc_id.lower(), session_id.lower()])
    except ValidationError as exc:
        if exc.identifier in _BLANK_TEMPLATE_IDENTIFIERS:
            return None
        return exc.identifier
    return None


class TestBundledDefinitions:
    """Every bundled definition parses, resolves, and validates -- or is listed."""

    def test_every_bundled_json_parses(self):
        """Every bundled file parses the way the languages actually read it.

        Not ``json.loads``: MATLAB's ``jsondecode`` accepts the bare tokens
        ``Inf``, ``-Inf`` and ``NaN``, and definition files written against it
        use them -- ``simple_calc_schema.json`` and
        ``valid_interval_schema.json`` declare ``"parameters": [-Inf,Inf,0]``
        for a double with no bounds. Those files are correct; NDI-matlab's own
        suite validates a simple_calc document against one of them. It was
        Python's stricter parser that had to catch up, which it now does in
        ``did.validate.loads_matlab_json``.

        Files the calculator packages supply (each one's ``ndi_common``,
        found through CalcDoc) are scanned too.
        """
        unparseable = []
        still_bad = set()
        found = [
            (base, path) for base in _ndi_common_roots() for path in sorted(base.rglob("*.json"))
        ]
        for root, path in found:
            # KNOWN_BAD_UPSTREAM_JSON is stored in POSIX form, so the
            # discovered relative path is normalised to match on Windows too.
            relative = PurePosixPath(*path.relative_to(root).parts).as_posix()
            try:
                _loads_as_matlab_reads(path.read_text())
            except ValueError as exc:
                if relative in KNOWN_BAD_UPSTREAM_JSON:
                    still_bad.add(relative)
                    continue
                unparseable.append(f"{relative}: {exc}")
            else:
                if relative in KNOWN_BAD_UPSTREAM_JSON:
                    raise AssertionError(
                        f"{relative} parses now -- delete it from "
                        "KNOWN_BAD_UPSTREAM_JSON in this file."
                    )
        assert not unparseable, "unparseable JSON in ndi_common:\n" + "\n".join(unparseable)

    def test_definitions_validate_or_are_listed(self):
        newly_broken = {}
        newly_fixed = []
        for doc_type, _path in _bundled_document_types():
            identifier = _structural_failure(doc_type)
            expected = KNOWN_UNVALIDATABLE_DEFINITIONS.get(
                doc_type
            ) or KNOWN_UNVALIDATABLE_FROM_DEPENDENCIES.get(doc_type)
            if identifier and not expected:
                newly_broken[doc_type] = identifier
            elif identifier and expected and identifier != expected:
                newly_broken[doc_type] = f"{identifier} (listed as {expected})"
            elif expected and not identifier:
                newly_fixed.append(doc_type)

        assert not newly_broken, (
            "document definitions that no longer validate against their own "
            "schemas:\n" + "\n".join(f"  {k}: {v}" for k, v in sorted(newly_broken.items()))
        )
        assert not newly_fixed, (
            "these definitions now validate -- delete them from the "
            "KNOWN_UNVALIDATABLE_* list in this file:\n"
            + "\n".join(f"  {t}" for t in sorted(newly_fixed))
        )

    def test_listed_entries_still_exist(self):
        """A renamed or deleted definition must not linger in either list."""
        own = {
            t for t, _ in _document_types_under(Path(str(ndi_common_PathConstants.DOCUMENT_PATH)))
        }
        stale = sorted(set(KNOWN_UNVALIDATABLE_DEFINITIONS) - own)
        assert not stale, (
            "KNOWN_UNVALIDATABLE_DEFINITIONS names definitions that no longer "
            "exist: " + ", ".join(stale)
        )
        if not ndi_common_PathConstants.CalcDoc:
            return
        calc = {
            t for root in ndi_common_PathConstants.CalcDoc for t, _ in _document_types_under(root)
        }
        stale = sorted(set(KNOWN_UNVALIDATABLE_FROM_DEPENDENCIES) - calc)
        assert not stale, (
            "KNOWN_UNVALIDATABLE_FROM_DEPENDENCIES names definitions no "
            "installed calculator package has: " + ", ".join(stale)
        )


# ---------------------------------------------------------------------------
# Upstream tripwire
# ---------------------------------------------------------------------------


def test_removing_a_file_bearing_document(tmp_path):
    """A document with a binary attached can be removed again.

    DID's sqlitedb grew a ``files`` table with
    ``FOREIGN KEY(doc_idx) REFERENCES docs(doc_idx)`` while ``_do_remove_doc``
    still deleted only ``doc_data`` and ``docs``, so every document carrying a
    file was un-removable (``sqlite3.IntegrityError``).  Fixed upstream in
    VH-Lab/DID-python#39; kept here as the NDI-side regression, since
    ``session.database_rm`` is where it surfaced.
    """
    from ndi.session.dir import ndi_session_dir

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    session = ndi_session_dir("file_bearing", session_dir)

    payload = tmp_path / "generic_file.ext"
    payload.write_bytes(b"payload")

    doc = session.newdocument("data/generic_file")
    doc.document_properties["generic_file"]["dateCreated"] = 0
    doc.document_properties["generic_file"]["dateUpdated"] = 0
    doc.document_properties["files"] = {
        "file_list": ["generic_file.ext"],
        "file_info": [
            {
                "name": "generic_file.ext",
                "locations": [
                    {
                        "uid": ndi_ido().id,
                        "location": str(payload),
                        "location_type": "file",
                        "ingest": 0,
                        "delete_original": 0,
                    }
                ],
            }
        ],
    }
    session.database_add(doc)
    session.database_rm(doc)

    assert session.database_search(ndi_query("base.id") == doc.id) == []


# ---------------------------------------------------------------------------
# Documents that refer to one another have to be offered together
# ---------------------------------------------------------------------------


class TestBatchAdd:
    """A set of documents is added in one call, as MATLAB does.

    ``did.database.validate_docs`` checks each dependency against "the superset
    of document ids already in the database and those in this batch, so a batch
    may depend on itself".  Adding one document at a time shrinks that batch to
    one, so anything referring to a document later in the list is judged to have
    a dangling dependency and is rejected.

    MATLAB hands the whole set over at once -- ``ndi.dataset.dir(reference,
    path_name, docs)`` -> ``add_docs(docs)`` -- so this never arose there.
    """

    def _subject_and_element(self):
        """An element and the subject it requires. ``subject_id`` is declared
        ``mustbenotempty``, so its value really is checked against the batch."""
        subject = ndi_document("subject", **{"base.name": "s"})
        element = ndi_document(
            "element",
            **{"base.name": "e", "element.type": "probe", "element.reference": 1},
        )
        element = element.set_dependency_value("subject_id", subject.id)
        return subject, element

    def test_dependent_document_first_is_rejected_one_at_a_time(self, tmp_path):
        """The failure this exists to prevent, at its source."""
        from did.validate import ValidationError

        from ndi.database import ndi_database

        db = ndi_database(tmp_path)
        _subject, element = self._subject_and_element()
        with pytest.raises(ValidationError):
            db.add(element)

    def test_the_same_pair_added_as_one_batch_is_accepted(self, tmp_path):
        from ndi.database import ndi_database

        db = ndi_database(tmp_path)
        subject, element = self._subject_and_element()

        # Dependent document first: order within the batch must not matter.
        db.add_many([element, subject])

        assert db.numdocs() == 2
        assert db.read(element.id) is not None
        assert db.read(subject.id) is not None

    def test_a_dataset_built_from_such_documents_keeps_them_all(self, tmp_path):
        """The path downloadDataset takes: ndi_dataset_dir(..., documents=...)."""
        from ndi.dataset import ndi_dataset_dir

        subject, element = self._subject_and_element()
        target = tmp_path / "ds"
        target.mkdir()
        dataset = ndi_dataset_dir("", target, documents=[element, subject])

        assert dataset.add_doc_failures == [], dataset.add_doc_failures
        stored = set(
            dataset._session._database._driver._db.get_doc_ids(
                dataset._session._database._driver._branch_id
            )
        )
        assert {element.id, subject.id} <= stored
