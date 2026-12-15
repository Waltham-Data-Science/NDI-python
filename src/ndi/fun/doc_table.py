"""
ndi.fun.doc_table - ndi_document-to-table conversion utilities.

MATLAB equivalents: +ndi/+fun/+docTable/*.m

Converts NDI documents into pandas DataFrames for analysis.
"""

from __future__ import annotations

from typing import Any

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            "pandas is required for ndi.fun.doc_table utilities. "
            "Install it with: pip install pandas"
        )


def ontologyTableRowDoc2Table(
    documents: list[Any],
    *,
    StackAll: bool = False,
) -> tuple[list[pd.DataFrame], list[list[str]], list[list[str]], list[list[str]]]:
    """Convert ontologyTableRow documents to grouped DataFrames.

    MATLAB equivalent: ndi.fun.doc.ontologyTableRowDoc2Table

    Groups documents by their ``variableNames`` field and extracts the
    ``data`` sub-dict from each document's ``ontologyTableRow`` section
    into DataFrame rows.

    Args:
        documents: List of NDI ndi_document objects with ontologyTableRow data.
        StackAll: If True, stack all documents into a single table
            regardless of variable names.  Default groups by variable names.

    Returns:
        Tuple ``(data_tables, doc_ids, session_ids, dependency_ids)``
        where *data_tables* is a list of DataFrames (one per group),
        *doc_ids* is a list of string lists containing the document IDs
        for each group, *session_ids* is a list of string lists containing
        the session IDs, and *dependency_ids* is a list of string lists
        containing the dependency IDs.
    """
    _require_pandas()
    from ndi.fun.table import vstack

    # Extract per-document data rows, variable names, IDs, session IDs, and dependency IDs
    table_rows: list[pd.DataFrame] = []
    variable_names: list[str] = []
    doc_id_list: list[str] = []
    session_id_list: list[str] = []
    dependency_id_list: list[str] = []

    for doc in documents:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        if not isinstance(props, dict):
            continue

        otr = props.get("ontologyTableRow", {})
        if not isinstance(otr, dict):
            continue

        data = otr.get("data", {})
        if not isinstance(data, dict) or not data:
            continue

        var_names = otr.get("variableNames", "")
        base = props.get("base", {})
        doc_id = base.get("id", "")
        session_id = base.get("session_id", "")

        # Extract primary dependency ID
        dep_id = ""
        depends = props.get("depends_on", [])
        if isinstance(depends, list) and depends:
            first_dep = depends[0]
            if isinstance(first_dep, dict):
                dep_id = first_dep.get("value", "")

        table_rows.append(pd.DataFrame([data]))
        variable_names.append(var_names)
        doc_id_list.append(doc_id)
        session_id_list.append(session_id)
        dependency_id_list.append(dep_id)

    if not table_rows:
        return [], [], [], []

    if StackAll:
        combined = vstack(table_rows)
        return [combined], [doc_id_list], [session_id_list], [dependency_id_list]

    # Group by variableNames (preserving first-occurrence order)
    groups: dict[str, list[int]] = {}
    seen_order: list[str] = []
    for i, vn in enumerate(variable_names):
        if vn not in groups:
            groups[vn] = []
            seen_order.append(vn)
        groups[vn].append(i)

    data_tables: list[pd.DataFrame] = []
    doc_ids: list[list[str]] = []
    session_ids: list[list[str]] = []
    dependency_ids: list[list[str]] = []
    for vn in seen_order:
        indices = groups[vn]
        group_rows = [table_rows[i] for i in indices]
        group_doc_ids = [doc_id_list[i] for i in indices]
        group_session_ids = [session_id_list[i] for i in indices]
        group_dep_ids = [dependency_id_list[i] for i in indices]
        data_tables.append(vstack(group_rows))
        doc_ids.append(group_doc_ids)
        session_ids.append(group_session_ids)
        dependency_ids.append(group_dep_ids)

    return data_tables, doc_ids, session_ids, dependency_ids


def docCellArray2Table(
    documents: list[Any],
) -> pd.DataFrame:
    """Convert a list of NDI documents to a DataFrame.

    MATLAB equivalent: ndi.fun.docTable.docCellArray2Table

    Each document contributes one row.  The row is built from
    the document's properties dict, flattened one level deep.

    Args:
        documents: List of NDI ndi_document objects.

    Returns:
        DataFrame with one row per document.
    """
    _require_pandas()

    frames: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []

    for doc in documents:
        # MATLAB is `cellfun(@(doc) doc.to_table(), ...)` then vstack, so use
        # the document's own to_table when it really gives a frame.
        table = getattr(doc, "to_table", None)
        if callable(table):
            try:
                built = table()
            except Exception:  # noqa: BLE001 -- fall back to the properties
                built = None
            if isinstance(built, pd.DataFrame):
                frames.append(built)
                continue

        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        if not isinstance(props, dict):
            continue
        rows.append(_document_row(props))

    if rows:
        frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame()
    # ndi.fun.table.vstack: union of columns, first-encounter order.
    return pd.concat(frames, ignore_index=True, sort=False)


def _document_row(props: dict[str, Any]) -> dict[str, Any]:
    """One document's properties as a flat row, the way ``to_table`` does it.

    MATLAB's docCellArray2Table does not flatten anything itself -- it calls
    ``ndi.document/to_table``, which drops ``depends_on`` and ``files``, gives
    each dependency its own ``depends_on_NAME`` column, and flattens the rest
    with dot notation TO ANY DEPTH.

    This port flattened ``document_properties`` inline instead, one level
    deep, keeping both of the fields MATLAB removes. On the same document the
    two produced different columns entirely:

        port      base.id, base.name, depends_on, element.type, files.file_list
        to_table  base.id, base.name, depends_on_subject_id, element.type.nested

    -- a raw ``depends_on`` column and a ``files.*`` column that should not be
    there, no ``depends_on_*`` column that should, and a nested value left
    unflattened.
    """
    row: dict[str, Any] = {}

    for entry in props.get("depends_on") or []:
        if isinstance(entry, dict) and "name" in entry:
            row[f"depends_on_{entry['name']}"] = entry.get("value")

    def flatten(obj: dict[str, Any], prefix: str = "") -> None:
        for key, value in obj.items():
            if not prefix and key in ("depends_on", "files"):
                continue
            full = f"{prefix}{key}" if prefix else key
            if isinstance(value, dict):
                flatten(value, f"{full}.")
            else:
                row[full] = value

    flatten(props)
    return row


def element(
    session: Any,
) -> pd.DataFrame:
    """Create a summary table of element documents.

    MATLAB equivalent: ndi.fun.docTable.element

    Args:
        session: NDI session instance.

    Returns:
        DataFrame with element properties.
    """
    _require_pandas()
    from ndi.query import ndi_query

    docs = session.database_search(ndi_query("").isa("element"))
    rows: list[dict[str, Any]] = []

    for doc in docs:
        props = doc.document_properties
        el = props.get("element", {})
        base = props.get("base", {})
        # MATLAB's five pre-allocated base fields, under MATLAB's names:
        #   data.subject_id / element_id / element_name / element_type /
        #   element_reference
        # This port used id/name/reference/type and omitted subject_id
        # entirely, so no column matched and the subject link was absent.
        row = {
            "subject_id": _get_depends_on(props, "subject_id"),
            "element_id": base.get("id", ""),
            "element_name": el.get("name", ""),
            "element_type": el.get("type", ""),
            "element_reference": el.get("reference", 0),
        }
        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def subjectBasic(
    session: Any,
) -> pd.DataFrame:
    """Create a summary table of subject documents.

    MATLAB equivalent: ndi.fun.docTable.subject

    Args:
        session: NDI session instance.

    Returns:
        DataFrame with subject properties.
    """
    _require_pandas()
    from ndi.query import ndi_query

    docs = session.database_search(ndi_query("").isa("subject"))
    rows: list[dict[str, Any]] = []

    for doc in docs:
        props = doc.document_properties
        subj = props.get("subject", {})
        base = props.get("base", {})
        row = {
            "id": base.get("id", ""),
            "local_identifier": subj.get("local_identifier", ""),
            "description": subj.get("description", ""),
        }
        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def probe(
    session: Any,
) -> pd.DataFrame:
    """Create a summary table of probe documents.

    MATLAB equivalent: ndi.fun.docTable.probe

    Returns a DataFrame with columns:
        SubjectDocumentIdentifier, ProbeDocumentIdentifier, ProbeName,
        ProbeType, ProbeReference, ProbeLocationName, ProbeLocationOntology,
        CellTypeName, CellTypeOntology

    Args:
        session: NDI session or dataset instance.

    Returns:
        DataFrame with probe properties.
    """
    _require_pandas()
    from ndi.query import ndi_query

    # 1. Get all element docs that are probes
    docs = session.database_search(ndi_query("").isa("probe"))
    if not docs:
        # Fallback: try all element docs
        docs = session.database_search(ndi_query("").isa("element"))

    # 2. Build probe_location index: probe_id -> location info
    probe_loc_docs = session.database_search(ndi_query("").isa("probe_location"))
    loc_by_probe: dict[str, dict] = {}
    for pld in probe_loc_docs:
        props = pld.document_properties if hasattr(pld, "document_properties") else pld
        probe_id = _get_depends_on(props, "probe_id")
        if probe_id:
            pl = props.get("probe_location", {})
            loc_by_probe[probe_id] = pl

    # 3. Build openminds_element index: element_id -> cell type info
    om_elem_docs = session.database_search(ndi_query("").isa("openminds_element"))
    ct_by_element: dict[str, dict] = {}
    for omed in om_elem_docs:
        props = omed.document_properties if hasattr(omed, "document_properties") else omed
        element_id = _get_depends_on(props, "element_id")
        if element_id:
            fields = props.get("openminds", {}).get("fields", {})
            ct_by_element[element_id] = fields

    # 4. Build rows
    rows: list[dict[str, Any]] = []
    for doc in docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        el = props.get("element", {})
        base = props.get("base", {})
        probe_id = base.get("id", "")

        row: dict[str, Any] = {
            "SubjectDocumentIdentifier": _get_depends_on(props, "subject_id"),
            "ProbeDocumentIdentifier": probe_id,
            "ProbeName": el.get("name", ""),
            "ProbeType": el.get("type", ""),
            "ProbeReference": el.get("reference", 0),
        }

        # ndi_probe location
        loc = loc_by_probe.get(probe_id, {})
        row["ProbeLocationName"] = loc.get("name", "")
        row["ProbeLocationOntology"] = loc.get("ontology_name", "")

        # Cell type
        ct = ct_by_element.get(probe_id, {})
        row["CellTypeName"] = ct.get("name", "")
        row["CellTypeOntology"] = ct.get("preferredOntologyIdentifier", "")

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def epoch(
    session: Any,
) -> pd.DataFrame:
    """Create a summary table of epoch-related documents.

    MATLAB equivalent: ndi.fun.docTable.epoch

    Builds one row per (epoch, probe) combination by parsing the
    ``epochfiles_ingested`` documents and cross-referencing with
    ``stimulus_bath`` and ``openminds_stimulus`` documents.

    Returns a DataFrame with columns:
        EpochNumber, EpochDocumentIdentifier, ProbeDocumentIdentifier,
        SubjectDocumentIdentifier, MixtureName, MixtureOntology,
        ApproachName, ApproachOntology

    Args:
        session: NDI session or dataset instance.

    Returns:
        DataFrame with epoch timing and stimulus information.
    """
    _require_pandas()
    import csv
    import io

    from ndi.query import ndi_query

    # 1. Build element name → (id, subject_id) map
    elem_docs = session.database_search(ndi_query("").isa("element"))
    elem_by_key: dict[str, dict] = {}
    for doc in elem_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        el = props.get("element", {})
        base = props.get("base", {})
        name = el.get("name", "")
        ref = el.get("reference", 0)
        etype = el.get("type", "")
        key = f"{name}|{ref}|{etype}"
        elem_by_key[key] = {
            "id": base.get("id", ""),
            "subject_id": _get_depends_on(props, "subject_id"),
        }

    # 2. Build epoch → stimulus_bath mapping
    sb_docs = session.database_search(ndi_query("").isa("stimulus_bath"))
    sb_by_epoch: dict[str, list[dict]] = {}
    for doc in sb_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        eid = props.get("epochid", {}).get("epochid", "")
        if eid:
            sb = props.get("stimulus_bath", {})
            sb_by_epoch.setdefault(eid, []).append(sb)

    # 3. Build epoch → openminds_stimulus (approach) mapping
    approach_docs = session.database_search(ndi_query("").isa("openminds_stimulus"))
    approach_by_epoch: dict[str, list[dict]] = {}
    for doc in approach_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        eid = props.get("epochid", {}).get("epochid", "")
        if eid:
            fields = props.get("openminds", {}).get("fields", {})
            approach_by_epoch.setdefault(eid, []).append(fields)

    # 4. Parse epochfiles_ingested docs to get epoch → probe mappings
    efi_docs = session.database_search(ndi_query("").isa("epochfiles_ingested"))
    epoch_counter: dict[str, int] = {}  # probe_id -> running count
    rows: list[dict[str, Any]] = []

    for doc in efi_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        ef = props.get("epochfiles_ingested", {})
        epoch_id = ef.get("epoch_id", "")
        epm_str = ef.get("epochprobemap", "")

        if not epm_str or not epoch_id:
            continue

        # Parse TSV epochprobemap
        try:
            reader = csv.DictReader(io.StringIO(epm_str), delimiter="\t")
            probes_in_epoch = list(reader)
        except Exception:
            continue

        # Mixture info for this epoch, from EVERY bath applied in it -- MATLAB
        # vstacks them all and dedupes; taking only the first would drop the
        # second drug of a two-bath epoch.
        sbs = sb_by_epoch.get(epoch_id, [])
        mixture_name, mixture_ont = _mixture_columns(
            [sb.get("mixture_table", "") for sb in sbs if isinstance(sb, dict)]
        )

        # Approach info for this epoch
        approaches = approach_by_epoch.get(epoch_id, [])
        approach_name = ""
        approach_ont = ""
        if approaches:
            approach_name = approaches[0].get("name", "")
            approach_ont = approaches[0].get("preferredOntologyIdentifier", "")

        for probe_entry in probes_in_epoch:
            pname = probe_entry.get("name", "")
            pref = probe_entry.get("reference", "0")
            ptype = probe_entry.get("type", "")

            # Convert reference to int for matching
            try:
                pref_int = int(pref)
            except (ValueError, TypeError):
                pref_int = 0

            key = f"{pname}|{pref_int}|{ptype}"
            elem_info = elem_by_key.get(key, {})
            probe_id = elem_info.get("id", "")
            subject_id = elem_info.get("subject_id", "")

            # ndi_epoch_epoch counter per probe
            epoch_counter.setdefault(probe_id, 0)
            epoch_counter[probe_id] += 1

            rows.append(
                {
                    "EpochNumber": epoch_counter[probe_id],
                    "EpochDocumentIdentifier": epoch_id,
                    "ProbeDocumentIdentifier": probe_id,
                    "SubjectDocumentIdentifier": subject_id,
                    "MixtureName": mixture_name,
                    "MixtureOntology": mixture_ont,
                    "ApproachName": approach_name,
                    "ApproachOntology": approach_ont,
                }
            )

    return pd.DataFrame(rows) if rows else pd.DataFrame()


#: MATLAB builds the type filter as
#: ``['https://openminds.om-i.org/types/', type]``.
OPENMINDS_TYPE_URL_PREFIX = "https://openminds.om-i.org/types/"


def _props(doc: Any) -> dict[str, Any]:
    props = doc.document_properties if hasattr(doc, "document_properties") else doc
    return props if isinstance(props, dict) else {}


def _doc_id(doc: Any) -> str:
    return str(_props(doc).get("base", {}).get("id", ""))


def _openminds_type(doc: Any) -> str:
    return str(_props(doc).get("openminds", {}).get("openminds_type", ""))


def _openminds_fields(doc: Any) -> dict[str, Any]:
    fields = _props(doc).get("openminds", {}).get("fields", {})
    return fields if isinstance(fields, dict) else {}


def _dependency_value(doc: Any, name: str) -> str:
    """The value of the dependency called *name*, '' when absent.

    MATLAB uses ``dependency_value(name)`` and catches the error; taking the
    FIRST dependency instead, as this port did, returns another document's id
    whenever a document has more than one.
    """
    return _get_depends_on(_props(doc), name)


def _single_text(value: Any, label: str) -> str:
    """MATLAB errors unless *value* is a single string."""
    if value is None or value == "" or value == []:
        return ""
    if isinstance(value, str):
        return value
    items = list(value)
    if len(items) != 1:
        raise ValueError(f"{label} must be a single string.")
    return str(items[0])


def openminds(
    session: Any,
    doc_type: str = "openminds",
    *,
    depends_on: list[str] | None = None,
    errorIfEmpty: bool = False,
    depends_on_docs: dict | None = None,
    allOpenMindsDocs: dict | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Gather OpenMINDS document properties into a table.

    MATLAB equivalent: ndi.fun.docTable.openminds

    Args:
        session: NDI session instance.
        doc_type: OpenMINDS document type to query.
        depends_on: Dependency names to extract.
        errorIfEmpty: If True, raise an error when no documents found.
        depends_on_docs: Pre-fetched dependency documents (optimization).
        allOpenMindsDocs: Pre-fetched openminds documents (optimization).

    Returns:
        Tuple of ``(table, doc_ids, dependency_ids)`` where *table* is a
        DataFrame with OpenMINDS document properties, *doc_ids* is a list
        of document IDs, and *dependency_ids* is a list of primary
        dependency IDs.
    """
    _require_pandas()
    from ndi.query import ndi_query

    # `type` is an openMINDS TYPE, matched against
    # document_properties.openminds.openminds_type, NOT a document class.
    # This port ran `isa(type)` -- an isa query for a document class literally
    # named e.g. "Strain" -- so it selected the wrong documents (usually
    # none), and then read the fields from props[type] rather than
    # props["openminds"]["fields"], so every row came back holding nothing but
    # an id. depends_on, depends_on_docs and allOpenMindsDocs were accepted
    # and never read, and the third output took the FIRST dependency rather
    # than the one named by depends_on.
    type_url = f"{OPENMINDS_TYPE_URL_PREFIX}{doc_type}"
    want = _single_text(depends_on, "depends_on")

    if depends_on_docs and allOpenMindsDocs and want:
        # MATLAB's optimised path: filter the pre-fetched lists, no new query.
        wanted_ids = {_doc_id(d) for d in depends_on_docs}
        type_docs = [
            d
            for d in allOpenMindsDocs
            if _openminds_type(d) == type_url and _dependency_value(d, want) in wanted_ids
        ]
    else:
        type_docs = [
            d
            for d in session.database_search(ndi_query("").isa("openminds"))
            if _openminds_type(d) == type_url
        ]

    if not type_docs:
        if errorIfEmpty:
            raise ValueError(f'No documents of type "{doc_type}" were found.')
        return pd.DataFrame(), [], []

    rows: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    dependency_ids: list[str] = []

    for doc in type_docs:
        doc_ids.append(_doc_id(doc))
        dependency_ids.append(_dependency_value(doc, want) if want else "")

        fields = _openminds_fields(doc)
        ontology_key = next(
            (k for k in fields if "ontology" in k.lower()),
            "",
        )
        rows.append(
            {
                f"{doc_type}Name": fields.get("name", ""),
                f"{doc_type}Ontology": fields.get(ontology_key, "") if ontology_key else "",
            }
        )

    return pd.DataFrame(rows), doc_ids, dependency_ids


def treatment(
    session: Any,
    *,
    depends_on: str = "subject_id",
    errorIfEmpty: bool = False,
    depends_on_docs: dict | None = None,
    hideMixtureTable: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Gather treatment document properties into a table.

    MATLAB equivalent: ndi.fun.docTable.treatment

    Args:
        session: NDI session instance.
        depends_on: Dependency name to extract (default ``'subject_id'``).
        errorIfEmpty: If True, raise an error when no documents found.
        depends_on_docs: Pre-fetched dependency documents (optimization).
        hideMixtureTable: If True (default), exclude mixture-related
            columns from the output table.

    Returns:
        Tuple of ``(table, doc_ids, dependency_ids)`` where *table* is a
        DataFrame with treatment document properties, *doc_ids* is a list
        of document IDs, and *dependency_ids* is a list of dependency IDs.
    """
    _require_pandas()
    from ndi.query import ndi_query

    # treatment_drug is a sibling class of treatment, not a subclass, so a
    # query for "treatment" alone never returns one -- and treatment_drug is
    # where mixture_table lives. Without it the drug columns below could not
    # exist at all, which is half of why they did not (issue #138).
    docs = session.database_search(
        ndi_query("").isa("treatment") | ndi_query("").isa("treatment_drug")
    )
    rows: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    dependency_ids: list[str] = []

    for doc in docs:
        props = doc.document_properties
        base = props.get("base", {})
        treat = props.get("treatment", {})
        doc_id = base.get("id", "")
        row = {"id": doc_id}
        if isinstance(treat, dict):
            row.update(treat)

        drug = props.get("treatment_drug", {})
        if isinstance(drug, dict) and drug:
            row.update(_drug_treatment_row(drug))

        rows.append(row)
        doc_ids.append(doc_id)

        # Extract dependency
        dep_id = ""
        dep_list = props.get("depends_on", [])
        if isinstance(dep_list, list):
            for dep in dep_list:
                if isinstance(dep, dict) and dep.get("name") == depends_on:
                    dep_id = dep.get("value", "")
                    break
        dependency_ids.append(dep_id)

    if errorIfEmpty and not rows:
        raise ValueError("No treatment documents found in session.")

    table = pd.DataFrame(rows) if rows else pd.DataFrame()

    # MATLAB drops only the RAW table column; the three derived columns are
    # produced either way (treatment.m:110-118 computes them before testing
    # the flag). Dropping every column with "Mixture" in its name -- which is
    # what this did -- threw away the expansion as well as the source.
    if hideMixtureTable and "DrugTreatmentMixtureTable" in table.columns:
        table = table.drop(columns=["DrugTreatmentMixtureTable"])

    return table, doc_ids, dependency_ids


def _drug_treatment_row(drug: dict[str, Any]) -> dict[str, Any]:
    """One treatment_drug document's fields, under MATLAB's column names.

    MATLAB equivalent: the ``treatment_drug`` branch of
    ``ndi.fun.docTable.treatment`` -- the ``drugTreatmentFieldsOld`` ->
    ``drugTreatmentFields`` rename (treatment.m:58-63), plus the mixture
    expansion at treatment.m:110.

    The expansion is three columns derived from the stored table:
    ``DrugTreatmentMixtureName``, ``...Quantity`` (value and unit, as MATLAB
    composes it with ``%g``), and ``...Ontology``. MATLAB writes them
    UNCONDITIONALLY -- ``hideMixtureTable`` governs only whether the raw
    table column survives alongside them.

    DIVERGENCE, deliberate: MATLAB assigns the mixture columns straight from
    the parsed table, which fits a table row only when the mixture has ONE
    compound. Real mixtures have several -- ``mixtureStr2mixtureTable``
    builds one row per compound of a string like ``'saline,3*TTX'``. Rather
    than mirror an assignment that cannot represent them, the compounds are
    comma-joined into a single cell, which is both what the sibling
    ``docTable/epoch`` does with the same data (``join(mixtures.name,',')``)
    and what this function's own header promises: "strings become
    comma-separated lists".
    """
    from ..database_fun import readtablechar

    renames = {
        "location_name": "DrugTreatmentLocationName",
        "location_ontologyName": "DrugTreatmentLocationOntology",
        "location_ontologyNode": "DrugTreatmentLocationOntology",
        "mixture_table": "DrugTreatmentMixtureTable",
        "administration_onset_time": "DrugTreatmentOnsetTime",
        "administration_offset_time": "DrugTreatmentOffsetTime",
        "administration_duration": "DrugTreatmentDuration",
    }

    row: dict[str, Any] = {}
    for key, value in drug.items():
        if isinstance(value, str):
            value = value.strip()
        # MATLAB skips a field that is empty or NaN rather than carrying a
        # blank column through the vstack.
        if value is None or value == "" or (isinstance(value, float) and value != value):
            continue
        row[renames.get(key, key)] = value

    text = drug.get("mixture_table", "")
    if isinstance(text, str) and text.strip():
        try:
            table = readtablechar(text, ".txt", Delimiter=",")
        except Exception:  # noqa: BLE001 - an unreadable mixture expands to nothing
            return row

        names = [str(v) for v in table.get("name", [])]
        nodes = [str(v) for v in table.get("ontologyName", [])]
        values = list(table.get("value", []))
        units = [str(u) for u in table.get("unitName", [])]
        # MATLAB uses unitName{1} for every row -- one unit for the mixture,
        # not one per compound -- so a mixture is quoted in its own unit.
        unit = units[0] if units else ""

        row["DrugTreatmentMixtureName"] = ",".join(names)
        row["DrugTreatmentMixtureOntology"] = ",".join(nodes)
        row["DrugTreatmentMixtureQuantity"] = ",".join(
            f"{_matlab_g(v)} {unit}".strip() for v in values
        )

    return row


def _matlab_g(value: Any) -> str:
    """A number as MATLAB's ``%g`` writes it.

    ``compose("%g %s", ...)`` is what puts the quantity in the table, and
    Python's ``%g`` agrees with it on the cases that occur here -- 2 rather
    than 2.0, 0.0001 rather than 1e-04 only above the exponent threshold.
    A value that is not a number is passed through as its own text.
    """
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _mixture_columns(mixture_tables: list[str]) -> tuple[str, str]:
    """The compound names and ontology nodes named by stimulus_bath mixtures.

    MATLAB equivalent: the mixture half of ``ndi.fun.docTable.epoch`` --
    ``vstack`` every bath's ``mixture_table``, ``unique(...,'stable')`` the
    result, then ``join(...,',')`` the name and ontologyName columns.

    A bath's mixture is a DELIMITED TABLE stored as a string, one row per
    compound, with columns ontologyName, name, value, ontologyUnit, unitName.
    It is NOT ``stimulus_bath.location``, which names where the bath was
    applied; reading the location into a column called MixtureName is the bug
    this replaces (issue #138), and it was silent because a location name is
    a perfectly plausible-looking string to find there.

    Returns:
        ``(names, ontology_nodes)``, each a comma-joined string in first-seen
        order, empty when no bath carries a readable mixture table.
    """
    from ..database_fun import readtablechar

    names: list[str] = []
    nodes: list[str] = []
    for text in mixture_tables:
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            table = readtablechar(text, ".txt", Delimiter=",")
        except Exception:  # noqa: BLE001 - an unparseable mixture names no compound
            continue
        row_names = [str(v) for v in table.get("name", [])]
        row_nodes = [str(v) for v in table.get("ontologyName", [])]
        # Pad so a table missing one column still contributes the other, and
        # the two outputs stay row-aligned.
        for i in range(max(len(row_names), len(row_nodes))):
            name = row_names[i] if i < len(row_names) else ""
            node = row_nodes[i] if i < len(row_nodes) else ""
            if (name, node) in zip(names, nodes):
                continue  # unique(...,'stable')
            names.append(name)
            nodes.append(node)

    return ",".join(names), ",".join(nodes)


def _get_depends_on(props: dict, name: str) -> str:
    """Extract a depends_on value by name from document properties."""
    deps = props.get("depends_on", [])
    if isinstance(deps, dict):
        deps = [deps]
    if not isinstance(deps, list):
        return ""
    for dep in deps:
        if isinstance(dep, dict) and dep.get("name") == name:
            val = dep.get("value", "")
            return val if isinstance(val, str) else ""
    return ""


def subject(
    session: Any,
    *,
    hideMixtureTable: bool = True,
) -> pd.DataFrame:
    """Create a rich subject summary joining subject, openminds, and treatment data.

    MATLAB equivalent: ndi.fun.docTable.subject

    Builds a comprehensive table with one row per subject, including strain,
    species, genetic strain type, biological sex, and treatment information
    from linked ``openminds_subject`` and ``treatment`` documents.

    Args:
        session: NDI session or dataset instance.
        hideMixtureTable: If True (default), exclude mixture-related
            columns from the output table.

    Returns:
        DataFrame with columns: SubjectDocumentIdentifier,
        SessionIdentifier, SubjectLocalIdentifier,
        StrainName, StrainOntology, GeneticStrainTypeName,
        SpeciesName, SpeciesOntology, BackgroundStrainName,
        BackgroundStrainOntology, BiologicalSexName, BiologicalSexOntology,
        Treatment_FoodRestrictionOnsetTime, Treatment_FoodRestrictionOffsetTime.
    """
    _require_pandas()
    from ndi.query import ndi_query

    # 1. Get all subject docs — build subject_id → base info
    subject_docs = session.database_search(ndi_query("").isa("subject"))
    subject_info: dict[str, dict[str, str]] = {}
    for doc in subject_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        if not isinstance(props, dict):
            continue
        base = props.get("base", {})
        subj = props.get("subject", {})
        sid = base.get("id", "")
        if sid:
            subject_info[sid] = {
                "SubjectDocumentIdentifier": sid,
                # MATLAB names this column SessionIdentifier.
                "SessionIdentifier": base.get("session_id", ""),
                "SubjectLocalIdentifier": subj.get("local_identifier", ""),
            }

    if not subject_info:
        return pd.DataFrame()

    # 2. Get all openminds_subject docs — index by subject_id and type
    om_docs = session.database_search(ndi_query("").isa("openminds_subject"))

    # Per-subject openminds data: {subject_id: {type: [doc_props, ...]}}
    om_by_subject: dict[str, dict[str, list[dict]]] = {sid: {} for sid in subject_info}

    for doc in om_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        if not isinstance(props, dict):
            continue
        subj_id = _get_depends_on(props, "subject_id")
        if subj_id not in om_by_subject:
            continue
        om = props.get("openminds", {})
        if not isinstance(om, dict):
            continue
        om_type = om.get("openminds_type", "")
        short_type = om_type.rsplit("/", 1)[-1] if "/" in om_type else om_type
        om_by_subject[subj_id].setdefault(short_type, []).append(om)

    # 3. Get all treatment/measurement docs — index by subject_id
    # MATLAB queries: treatment | treatment_drug | virus_injection | measurement
    treat_docs = session.database_search(ndi_query("").isa("treatment"))
    for extra_type in ("treatment_drug", "virus_injection", "measurement"):
        try:
            treat_docs.extend(session.database_search(ndi_query("").isa(extra_type)))
        except Exception:
            pass
    treat_by_subject: dict[str, list[dict]] = {sid: [] for sid in subject_info}

    for doc in treat_docs:
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        if not isinstance(props, dict):
            continue
        subj_id = _get_depends_on(props, "subject_id")
        if subj_id in treat_by_subject:
            # Try treatment, then measurement property
            treat = props.get("treatment", props.get("measurement", {}))
            if isinstance(treat, dict):
                treat_by_subject[subj_id].append(treat)

    # 4. Build rows
    rows: list[dict[str, Any]] = []
    for sid, info in subject_info.items():
        row = dict(info)  # copy base fields

        om_data = om_by_subject.get(sid, {})

        # Strain: find main strain (has non-empty backgroundStrain) vs background
        strains = om_data.get("Strain", [])
        main_strain: dict = {}
        bg_strain: dict = {}
        if len(strains) == 1:
            main_strain = strains[0]
        elif len(strains) >= 2:
            # Main strain has non-empty backgroundStrain field
            for s in strains:
                fields = s.get("fields", {})
                bg = fields.get("backgroundStrain", [])
                if bg:
                    main_strain = s
                else:
                    bg_strain = s
            if not main_strain:
                main_strain = strains[0]
                bg_strain = strains[1] if len(strains) > 1 else {}

        main_fields = main_strain.get("fields", {}) if main_strain else {}
        bg_fields = bg_strain.get("fields", {}) if bg_strain else {}
        row["StrainName"] = main_fields.get("name", "")
        row["StrainOntology"] = main_fields.get("ontologyIdentifier", "")
        row["BackgroundStrainName"] = bg_fields.get("name", "")
        row["BackgroundStrainOntology"] = bg_fields.get("ontologyIdentifier", "")

        # GeneticStrainType: pick the one matching the main strain
        gst_docs = om_data.get("GeneticStrainType", [])
        gst_name = ""
        if len(gst_docs) == 1:
            gst_name = gst_docs[0].get("fields", {}).get("name", "")
        elif len(gst_docs) >= 2:
            # Prefer 'transgenic'/'mutant' for the main strain type
            for g in gst_docs:
                n = g.get("fields", {}).get("name", "")
                if n and n != "wildtype":
                    gst_name = n
                    break
            if not gst_name:
                gst_name = gst_docs[0].get("fields", {}).get("name", "")
        row["GeneticStrainTypeName"] = gst_name

        # Species
        species_docs = om_data.get("Species", [])
        if species_docs:
            sp = species_docs[0].get("fields", {})
            row["SpeciesName"] = sp.get("name", "")
            row["SpeciesOntology"] = sp.get("preferredOntologyIdentifier", "")
        else:
            row["SpeciesName"] = ""
            row["SpeciesOntology"] = ""

        # BiologicalSex
        sex_docs = om_data.get("BiologicalSex", [])
        if sex_docs:
            sx = sex_docs[0].get("fields", {})
            row["BiologicalSexName"] = sx.get("name", "")
            row["BiologicalSexOntology"] = sx.get("preferredOntologyIdentifier", "")
        else:
            row["BiologicalSexName"] = ""
            row["BiologicalSexOntology"] = ""

        # Treatments: dynamic columns via ontology lookup
        # Matches MATLAB treatment.m logic: ontologyName -> short_name -> column
        treatments = treat_by_subject.get(sid, [])
        for t in treatments:
            ontology_name = t.get("ontologyName", "")
            treat_name = t.get("name", "")
            string_value = (t.get("string_value") or "").strip()
            numeric_value = t.get("numeric_value")
            # numeric_value of [] means absent
            if isinstance(numeric_value, list) and not numeric_value:
                numeric_value = None

            # Determine column prefix via ontology lookup
            col_prefix = ""
            if ontology_name:
                try:
                    from ndi.ontology import lookup as ontology_lookup

                    result = ontology_lookup(ontology_name)
                    if result and result.short_name:
                        col_prefix = result.short_name
                except Exception:
                    pass
            if not col_prefix:
                from ndi.fun.name_utils import name_to_variable_name

                col_prefix = name_to_variable_name(treat_name or ontology_name)
            if not col_prefix:
                continue

            # Determine column(s) based on value types
            # (matching MATLAB treatment.m lines 135-156)
            #
            # MATLAB priority: 1) datetime check, 2) ontology ":" check
            # Datetime strings (e.g. "03-Nov-2023 07:53:00") contain ":"
            # but should NOT be treated as ontology references.
            is_datetime = False
            if string_value:
                try:
                    from dateutil.parser import parse as _date_parse

                    _date_parse(string_value)
                    is_datetime = True
                except Exception:
                    pass

            ontology_resolved = False
            if string_value and not is_datetime and ":" in string_value:
                # Try ontology lookup — only create Name/Ontology if it resolves
                try:
                    from ndi.ontology import lookup as ontology_lookup

                    val_result = ontology_lookup(string_value)
                    if val_result and val_result.name:
                        row[f"{col_prefix}Name"] = val_result.name
                        row[f"{col_prefix}Ontology"] = val_result.id or string_value
                        ontology_resolved = True
                except Exception:
                    pass
                if not ontology_resolved:
                    # Lookup failed — store raw value in Name/Ontology
                    row[f"{col_prefix}Name"] = string_value
                    row[f"{col_prefix}Ontology"] = string_value
                    ontology_resolved = True

            if ontology_resolved:
                pass  # Already handled above
            elif string_value and numeric_value is not None:
                row[f"{col_prefix}Number"] = numeric_value
                row[f"{col_prefix}String"] = string_value
            elif string_value:
                row[col_prefix] = string_value
            elif numeric_value is not None:
                row[col_prefix] = numeric_value

        rows.append(row)

    # Column order: fixed metadata first, then dynamic treatment columns
    fixed_cols = [
        "SubjectDocumentIdentifier",
        "SessionIdentifier",
        "SubjectLocalIdentifier",
        "StrainName",
        "StrainOntology",
        "GeneticStrainTypeName",
        "SpeciesName",
        "SpeciesOntology",
        "BackgroundStrainName",
        "BackgroundStrainOntology",
        "BiologicalSexName",
        "BiologicalSexOntology",
    ]
    df = pd.DataFrame(rows)
    # Dynamic treatment columns sorted alphabetically
    all_cols = list(df.columns)
    treatment_cols = sorted(c for c in all_cols if c not in fixed_cols)
    col_order = [c for c in fixed_cols if c in all_cols] + treatment_cols
    df = df[col_order]

    if hideMixtureTable:
        # Remove mixture-related columns when hideMixtureTable is True
        mixture_cols = [c for c in df.columns if "Mixture" in c or "mixture" in c]
        if mixture_cols:
            df = df.drop(columns=mixture_cols)

    return df


# Backward-compatible aliases
ontology_table_row_doc_to_table = ontologyTableRowDoc2Table
doc_cell_array_to_table = docCellArray2Table
element_table = element
subject_table = subjectBasic
probe_table = probe
epoch_table = epoch
openminds_table = openminds
treatment_table = treatment
subject_summary = subject


def roiElement(S: Any) -> tuple[pd.DataFrame, list[Any]]:  # noqa: N803 - MATLAB's argument name
    """The ROI elements of a session and the imaging probe each one is on.

    MATLAB equivalent: ndi.fun.docTable.roiElement

    Returns ``(T, probes)``. ``probes`` is a list of the two-photon imaging
    probes of the ndi_session ``S``. ``T`` has one row for each element of
    type ``'roi'`` that is built on one of them, with the columns
    ``'elementId'``, ``'elementName'``, ``'probeIndex'`` (the index of its
    probe in ``probes``) and ``'subjectId'``.

    Python-specific Notes:
        ``probeIndex`` is 0-based: ``probes[row.probeIndex]`` is the probe.
    """
    _require_pandas()
    from ndi.query import ndi_query

    from .doc import dependencyValue

    probes = S.getprobes(type="two-photon-imaging")
    probe_ids = [p.id for p in probes]
    docs = S.database_search(ndi_query("").isa("element") & (ndi_query("element.type") == "roi"))
    rows = []
    for doc in docs:
        underlying = dependencyValue(doc, "underlying_element_id")
        if underlying in probe_ids:
            rows.append(
                {
                    "elementId": _doc_id(doc),
                    "elementName": str(_props(doc).get("element", {}).get("name", "")),
                    "probeIndex": probe_ids.index(underlying),
                    "subjectId": dependencyValue(doc, "subject_id"),
                }
            )
    T = pd.DataFrame(  # noqa: N806
        rows, columns=["elementId", "elementName", "probeIndex", "subjectId"]
    )
    return T, probes


def imageROI(S: Any, probe: Any, epoch: str) -> pd.DataFrame:  # noqa: N803
    """The position and outline of the cells of an imaging probe in a recording.

    MATLAB equivalent: ndi.fun.docTable.imageROI

    Reads the 'imageROI' documents of the imaging probe ``probe`` of the
    ndi_session ``S``. The result has one row per ROI element, with the
    columns ``'elementId'``, ``'x'`` and ``'y'`` (the centre, in pixels; x is
    the column and y is the row), ``'verticesX'`` and ``'verticesY'`` (the
    outline), ``'present'``, and ``'fromEpoch'``. The position is that in the
    recording ``epoch`` if the cell has an 'imageROI' document for it, and
    otherwise that in another recording; ``'fromEpoch'`` says which.

    Python-specific Notes:
        Positions are as stored, in MATLAB's pixel coordinates (the centre of
        the first pixel is (1, 1)); see ndi.fun.plot.fieldImage.
    """
    _require_pandas()
    import numpy as np

    from ndi.query import ndi_query

    from .doc import dependencyValue

    docs = S.database_search(
        ndi_query("").isa("imageROI") & ndi_query("").depends_on("image_element_id", probe.id)
    )
    rows: dict[str, dict[str, Any]] = {}
    for doc in docs:
        element_id = dependencyValue(doc, "element_id")
        epoch_here = str(_props(doc).get("epochid", {}).get("epochid", ""))
        if element_id in rows:
            if epoch_here != epoch or rows[element_id]["fromEpoch"] == epoch:
                continue  # keep what we have
        r = _props(doc).get("imageROI", {})
        rows[element_id] = {
            "elementId": element_id,
            "x": float(r.get("centroid_x")),
            "y": float(r.get("centroid_y")),
            "verticesX": np.asarray(_as_list(r.get("vertices_x")), dtype=float).reshape(-1),
            "verticesY": np.asarray(_as_list(r.get("vertices_y")), dtype=float).reshape(-1),
            "present": r.get("present"),
            "fromEpoch": epoch_here,
        }
    return pd.DataFrame(
        list(rows.values()),
        columns=["elementId", "x", "y", "verticesX", "verticesY", "present", "fromEpoch"],
    )


def imageFieldRegistration(S: Any) -> pd.DataFrame:  # noqa: N803
    """The depth, offset and initial drift of each imaging recording of a session.

    MATLAB equivalent: ndi.fun.docTable.imageFieldRegistration

    Reads the 'imageFieldRegistration' documents of the ndi_session ``S``.
    The result has one row per document, with the columns ``'probeId'`` (the
    imaging probe), ``'epochid'``, ``'groupName'`` (the stack),
    ``'referenceEpochid'``, ``'depth'``, ``'offsetX'``, ``'offsetY'``,
    ``'driftX'``, ``'driftY'`` (the initial drift) and
    ``'hasDriftCorrection'``.

    A cell at X in the 'imageROI' documents of a recording is at X - driftX
    in the first frame of that recording, and at X - driftX - offsetX in the
    coordinates of the stack.

    The result has no rows if the session has no such documents, or if the
    document type is not installed.
    """
    _require_pandas()
    from ndi.query import ndi_query

    from .doc import dependencyValue

    try:
        docs = S.database_search(ndi_query("").isa("imageFieldRegistration"))
    except Exception:  # noqa: BLE001 - as MATLAB's bare catch
        docs = []
    rows = []
    for doc in docs:
        r = _props(doc).get("imageFieldRegistration", {})
        rows.append(
            {
                "probeId": dependencyValue(doc, "image_element_id"),
                "epochid": str(_props(doc).get("epochid", {}).get("epochid", "")),
                "groupName": str(r.get("group_name", "")),
                "referenceEpochid": str(r.get("reference_epochid", "")),
                "depth": _nan_float(r.get("depth")),
                "offsetX": _nan_float(r.get("offset_x")),
                "offsetY": _nan_float(r.get("offset_y")),
                "driftX": _nan_float(r.get("initial_drift_x")),
                "driftY": _nan_float(r.get("initial_drift_y")),
                "hasDriftCorrection": bool(r.get("has_drift_correction")),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "probeId",
            "epochid",
            "groupName",
            "referenceEpochid",
            "depth",
            "offsetX",
            "offsetY",
            "driftX",
            "driftY",
            "hasDriftCorrection",
        ],
    )


def subjectAge(S: Any) -> pd.DataFrame:  # noqa: N803 - MATLAB's argument name
    """The subjects of a session, with date of birth, experiment date and age.

    MATLAB equivalent: ndi.fun.docTable.subjectAge

    The result has one row for each 'subject' document of the ndi_session
    ``S``, with the columns:

    - ``subjectId``: the id of the subject document
    - ``subjectName``: its local identifier (e.g. ``'f576@fitzpatricklab.org'``)
    - ``dateOfBirth``: the string of its 'date of birth' measurement (``''``
      if none)
    - ``experimentDate``: the string of its 'non-survival experiment time'
      treatment (``''`` if none)
    - ``ageDays``: experimentDate minus dateOfBirth, in days (NaN if either
      is missing or is not a yyyy-MM-dd date)
    - ``eyeOpeningDate``: the string of its eye opening treatment (natural or
      premature; ``''`` if none)
    - ``daysEyesOpen``: experimentDate minus eyeOpeningDate, in days. It is 0
      for eyes that were opened on the day of the experiment.
    """
    _require_pandas()
    from ndi.query import ndi_query

    docs = S.database_search(ndi_query("").isa("subject"))
    subject_id = [_doc_id(d) for d in docs]
    subject_name = [str(_props(d).get("subject", {}).get("local_identifier", "")) for d in docs]

    measurements = S.database_search(ndi_query("").isa("measurement"))
    treatments = S.database_search(ndi_query("").isa("treatment"))
    date_of_birth = _fill_by_subject(measurements, "measurement", "date of birth", subject_id)
    experiment_date = _fill_by_subject(
        treatments, "treatment", "non-survival experiment time", subject_id
    )
    eye_opening_date = _fill_by_subject(treatments, "treatment", "eye opening", subject_id)

    return pd.DataFrame(
        {
            "subjectId": subject_id,
            "subjectName": subject_name,
            "dateOfBirth": date_of_birth,
            "experimentDate": experiment_date,
            "ageDays": [_days_between(a, b) for a, b in zip(date_of_birth, experiment_date)],
            "eyeOpeningDate": eye_opening_date,
            "daysEyesOpen": [
                _days_between(a, b) for a, b in zip(eye_opening_date, experiment_date)
            ],
        },
        columns=[
            "subjectId",
            "subjectName",
            "dateOfBirth",
            "experimentDate",
            "ageDays",
            "eyeOpeningDate",
            "daysEyesOpen",
        ],
    )


def subjectAgeAcrossSessions(sessions: Any) -> pd.DataFrame:
    """The subjects of several sessions, with their ages.

    MATLAB equivalent: ndi.fun.docTable.subjectAgeAcrossSessions

    ``sessions`` is an ndi_dataset or a list of ndi_session objects (see
    ndi.fun.dataset.sessions). The result has one row for each subject of
    each session: the columns of :func:`subjectAge` plus ``'sessionIndex'``
    (the index in ``sessions``), ``'sessionName'`` (the reference of the
    session) and ``'sessionId'``.

    Python-specific Notes:
        ``sessionIndex`` is 0-based: ``sessions[row.sessionIndex]`` is the
        session.
    """
    _require_pandas()
    from .dataset import sessions as open_sessions
    from .session import name as session_name

    session_list = open_sessions(sessions)
    parts = []
    for i, session in enumerate(session_list):
        t = subjectAge(session)
        t["sessionIndex"] = i
        t["sessionName"] = session_name(session)
        t["sessionId"] = session.id()
        parts.append(t)
    if not parts:
        return pd.DataFrame(
            columns=[
                "subjectId",
                "subjectName",
                "dateOfBirth",
                "experimentDate",
                "ageDays",
                "eyeOpeningDate",
                "daysEyesOpen",
                "sessionIndex",
                "sessionName",
                "sessionId",
            ]
        )
    return pd.concat(parts, ignore_index=True)


def _as_list(value: Any) -> list[Any]:
    """A stored vector as a list (a scalar becomes one element, None none)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _nan_float(value: Any) -> float:
    """A stored number as a float; a missing one (JSON null) as NaN."""
    if value is None or value == []:
        return float("nan")
    return float(value)


def _fill_by_subject(
    docs: list[Any], field: str, name_part: str, subject_id: list[str]
) -> list[str]:
    """The string value of the documents whose name contains NAME_PART, per subject."""
    from .doc import dependencyValue

    values = [""] * len(subject_id)
    for doc in docs:
        p = _props(doc).get(field, {})
        if name_part not in str(p.get("name", "")).lower():
            continue
        subject = dependencyValue(doc, "subject_id")
        if subject in subject_id:
            values[subject_id.index(subject)] = str(p.get("string_value", ""))
    return values


def _days_between(first: str, second: str) -> float:
    """SECOND minus FIRST in days, both yyyy-MM-dd; NaN if either is not."""
    from datetime import datetime

    try:
        a = datetime.strptime(first.strip(), "%Y-%m-%d")
        b = datetime.strptime(second.strip(), "%Y-%m-%d")
    except (ValueError, AttributeError):
        return float("nan")
    return float((b - a).days)
