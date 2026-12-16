"""ndi.gui.nav.datasets_pane - the navigator's Datasets pane.

MATLAB counterpart: ``src/ndi/+ndi/+gui/+nav/datasetsPane.m``

A scrollable tree of the datasets and sessions available to the user, with a
context menu on every node. The pane is collapsible AND resizable, which
makes it the navigator's ELASTIC pane: it absorbs the leftover window height
so the panes below it keep hugging the bottom edge. Appending it in
:meth:`ndi.gui.navigator.Navigator.build_panes` is what finally takes the
layout out of its no-elastic branch.

WHERE THE LOGIC LIVES, AND WHY NOT HERE
Almost none of the decisions are in this file. The tree's contents come from
:mod:`ndi.gui.nav.datasets_model`, the message and menu-enablement rules from
:mod:`ndi.gui.nav.datasets_text`, and the cloud commands from
:mod:`ndi.gui.nav.datasets_cloud` -- all Qt-free and separately tested. What
is left here is widget construction and the wiring between the two, which is
the part a display is genuinely needed to check.

WHAT IS NOT PORTED, AND WHY THE PANE DOES NOT WAIT FOR IT

The per-session "Apps" menu is filled by :func:`session_apps`, which asks
:class:`ndi.gui.app.SessionApp` what apps exist rather than naming any --
so an app appears in the menu by existing, in either language.
``ndi.gui.app.ensembleMaker`` reached this menu without a line of this file
changing, which is the check that the mechanism was right; the other ten of
MATLAB's apps are not ported yet, and the menu also carries whatever apps
the user's own packages supply (see the
``GUI.Navigator.SessionAppPackages`` preference). The menu is built even
when discovery finds nothing: an empty "Apps" menu says "no apps found"
honestly, while omitting it would say "sessions have no apps", which is
false.

MATLAB's ``ndi.util.ListDialog``, used to pick a cloud dataset, is not
ported either -- Qt's ``QInputDialog.getItem`` is the same control, so there
is nothing to mirror.
"""

from __future__ import annotations

from typing import Any

from ..app.session_app import SessionApp
from ..cloud_colors import cloud_colors, rgb_to_hex
from . import datasets_cloud, datasets_model
from .datasets_text import (
    cloud_dataset_id_label,
    dataset_menu_enable,
    normalize_cloud_list,
    occupied_folder_message,
    workspace_name_error,
)
from .pane import NavPane
from .status_icon import status_icon

__all__ = [
    "DatasetsPane",
    "session_apps",
    "fetch_cloud_datasets",
    "GRIP_HEIGHT",
    "REFRESH_WIDTH",
    "PLUS_WIDTH",
]

#: Height of the thin divider strip at the bottom of the body, in pixels.
GRIP_HEIGHT = 6

#: Width of the header's right-hand control column, in pixels. MATLAB's
#: rightWidth: the "+" square, 4 px, and the refresh-symbol square.
REFRESH_WIDTH = 56

#: Width of the compact "+" button, in pixels.
PLUS_WIDTH = 26

#: The label of the root node holding sessions that belong to no dataset.
UNAFFILIATED_TEXT = "Unaffiliated sessions"


def session_apps() -> list[dict[str, Any]]:
    """The apps offered for a session, discovered dynamically.

    Returns records with ``Label``, ``Launch`` and ``Category``, as MATLAB's
    ``sessionApps`` does: ``Launch`` takes the session and opens the app.

    Nothing is hardcoded here in either language. The list comes from
    :meth:`ndi.gui.app.SessionApp.list`, so any class adopting that
    interface -- NDI's own, or one in a package the user named in the
    ``GUI.Navigator.SessionAppPackages`` preference -- appears here without
    this file, or the menu that consumes it, being touched.

    A discovery failure yields no apps rather than an error, as MATLAB's
    try/catch does: the rest of the session menu is still worth opening.
    """
    try:
        found = SessionApp.list()
    except Exception:  # noqa: BLE001 - a broken scan costs apps, not the menu
        found = []
    return [
        {
            "Label": str(entry.get("Name", "")),
            "Launch": _launcher(str(entry.get("Class", ""))),
            "Category": str(entry.get("Category", "") or ""),
        }
        for entry in found
    ]


def _launcher(app_class: str):
    """The ``Launch`` callable for APP_CLASS.

    A function of its own rather than a lambda in the comprehension, so each
    record closes over its own class name instead of the loop variable.
    """
    return lambda session: SessionApp.launch(app_class, session)


def fetch_cloud_datasets(is_public: bool) -> tuple[list[str], list[str]]:
    """The NDI Cloud dataset labels and their ids.

    Public reads the published catalogue; private lists the datasets in
    every organization the user belongs to, and prefixes each label with its
    organization's name when the user belongs to more than one.

    Entries whose id could not be extracted are DROPPED rather than listed
    with an empty id: a row the user can select but nothing can open is worse
    than a shorter list. Labels and ids stay index-aligned, which is what
    lets the picker return a position instead of matching text back.
    """
    from ...cloud.api import datasets as datasets_api

    if is_public:
        answer = datasets_api.getPublished()
    else:
        answer = datasets_api.listDatasets()

    records = normalize_cloud_list(_unwrap(answer))
    org_names = [
        str(record.get("organizationName") or "") if isinstance(record, dict) else ""
        for record in records
    ]
    show_org = not is_public and len(set(org_names)) > 1

    labels: list[str] = []
    ids: list[str] = []
    for record, org_name in zip(records, org_names, strict=True):
        identifier, label = cloud_dataset_id_label(record)
        if identifier:
            ids.append(identifier)
            labels.append(f"[{org_name}] {label}" if show_org and org_name else label)
    return labels, ids


def _unwrap(answer: Any) -> Any:
    """The payload of a cloud response, whether or not it is wrapped.

    The API helpers return an APIResponse for some calls and a plain dict or
    list for others, so the ``.data`` attribute is taken when present.
    """
    return getattr(answer, "data", answer)


class DatasetsPane(NavPane):
    """The navigator's Datasets pane: a tree of datasets and sessions."""

    #: Marks this pane as the elastic one. The layout module reads it with a
    #: default of False, mirroring MATLAB's isprop test.
    resizable = True

    def __init__(self, navigator: Any = None):
        super().__init__(
            navigator,
            title="Datasets",
            collapsible=True,
            engaged=True,
            min_height=100,
            height=220,
        )
        self.tree: Any = None
        self.grip: Any = None
        self.add_button: Any = None
        self.refresh_btn: Any = None
        #: Cached QMenu, built lazily on first "+" click and reused thereafter.
        self._add_menu: Any = None

        #: Datasets and sessions the user added by hand with "+", on top of
        #: whatever the workspace scan finds.
        self.user_datasets: list[Any] = []
        self.user_sessions: list[Any] = []

        #: Ids of datasets the user chose "Remove from list" on. They stay out
        #: of the tree (even if a variable holds them) until added again.
        self.hidden_dataset_ids: list[str] = []

        #: object id -> the user's variable names holding it. Rebuilt on each
        #: tree build, and used only to decorate node labels.
        self.ws_var_index: dict[str, list[str]] = {}

        #: The session apps opened from this pane, held so their windows are
        #: not garbage-collected out from under the user. See
        #: :meth:`launch_app`.
        self.launched_apps: list[Any] = []

        #: Windows opened from this pane's menus (DAQ system browser, cloud
        #: info dialog, comparison window, dataset browser), held for the same reason as ``launched_apps``.
        self.open_windows: list[Any] = []

    def has_body(self) -> bool:
        return True

    def right_width(self) -> float:
        return REFRESH_WIDTH

    def refresh(self) -> None:
        """Rebuild the tree from the model."""
        self.populate_tree()

    # ------------------------------------------------------------------
    # Qt construction
    # ------------------------------------------------------------------
    def build_body(self, container: Any) -> None:
        from PySide6 import QtWidgets

        layout = container.layout() or QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        from PySide6 import QtCore

        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_node_menu)
        layout.addWidget(self.tree, 1)

        c = cloud_colors()
        self.grip = QtWidgets.QFrame()
        self.grip.setFixedHeight(GRIP_HEIGHT)
        self.grip.setStyleSheet(f"background-color: {rgb_to_hex(c.light_blue)};")
        layout.addWidget(self.grip, 0)

        self.populate_tree()

    def build_header_right(self, layout: Any) -> None:
        """The header's right-hand controls: [+] then the refresh symbol."""
        from PySide6 import QtWidgets

        self.add_button = QtWidgets.QPushButton("+")
        self.add_button.setFixedWidth(PLUS_WIDTH)
        font = self.add_button.font()
        font.setBold(True)
        self.add_button.setFont(font)
        self.add_button.setToolTip("Add a dataset to the list")
        self.add_button.clicked.connect(self.on_add_button)
        self.accent_button(self.add_button)
        layout.addWidget(self.add_button)

        self.refresh_btn = self.refresh_button(
            "Rebuild the list of datasets and sessions", self.refresh
        )
        layout.addWidget(self.refresh_btn)

    # ------------------------------------------------------------------
    # the "+" add menu and its flows
    # ------------------------------------------------------------------
    def on_add_button(self) -> Any:
        """Pop the add menu under the "+" button.

        The menu is built once and reused across clicks, mirroring MATLAB's
        cache in ``AddMenu``. A rebuild per click would be cheap here but
        would drop any state (e.g. a highlighted last-selected action) the
        widget carries between opens.
        """
        menu = self._add_menu
        if menu is None:
            menu = self.build_add_menu()
            self._add_menu = menu
        if menu is not None and self.add_button is not None:
            menu.exec(self.add_button.mapToGlobal(self.add_button.rect().bottomLeft()))
        return menu

    def build_add_menu(self) -> Any:
        """The "+" menu: local first, then cloud."""
        from PySide6 import QtWidgets

        menu = QtWidgets.QMenu(self.panel)
        menu.addAction("New blank dataset...", self.new_blank_dataset)
        menu.addAction("Open dataset...", self.open_dataset)
        menu.addSeparator()
        menu.addAction("Open Public Cloud dataset...", lambda: self.open_cloud_dataset(True))
        menu.addAction("Open Private Cloud dataset...", lambda: self.open_cloud_dataset(False))
        menu.addAction("Browse my Cloud datasets...", self.browse_cloud_datasets)
        return menu

    def browse_cloud_datasets(self) -> Any:
        """Open the cloud dataset browser (MATLAB: ``browseCloudDatasets``).

        Its Open button downloads the chosen dataset into a folder and adds it
        here, through :meth:`open_cloud_dataset_by_id`.
        """
        from .cloud_dataset_browser import CloudDatasetBrowser

        try:
            browser = CloudDatasetBrowser(
                parent=self._parent_widget(),
                open_fcn=lambda cloud_id, name: self.open_cloud_dataset_by_id(
                    cloud_id, f"Open Cloud dataset: {name}"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), "NDI Cloud Datasets", success=False)
            return None
        self.open_windows.append(browser)
        browser.show()
        return browser

    def new_blank_dataset(self) -> Any:
        """Create a new dataset from a reference and a folder."""
        title = "New blank dataset"
        reference = self._ask_text("Reference (name) for the new dataset:", title)
        if reference is None:
            return None
        if not reference:
            self._alert("A dataset reference is required.", title, success=False)
            return None
        folder = self._ask_folder("Choose a folder for the new dataset")
        if not folder:
            return None
        try:
            from ...dataset import ndi_dataset_dir

            dataset = ndi_dataset_dir(reference, folder)
        except Exception as exc:  # noqa: BLE001
            self._alert(f"Could not create the dataset: {exc}", title, success=False)
            return None
        return self.add_user_dataset(dataset)

    def open_dataset(self) -> Any:
        """Open an existing dataset folder."""
        title = "Open dataset"
        folder = self._ask_folder("Open an existing dataset folder")
        if not folder:
            return None
        try:
            from ...dataset import ndi_dataset_dir

            dataset = ndi_dataset_dir(folder)
        except Exception as exc:  # noqa: BLE001
            self._alert(f"Could not open the dataset: {exc}", title, success=False)
            return None
        return self.add_user_dataset(dataset)

    def open_cloud_dataset(self, is_public: bool) -> Any:
        """Browse NDI Cloud, download documents only, and list the result.

        Documents only, never the binary files: the point is to look at a
        dataset, and pulling every file first would turn browsing a catalogue
        into a long download the user did not ask for.
        """
        title = "Open Public Cloud dataset" if is_public else "Open Private Cloud dataset"
        try:
            labels, ids = fetch_cloud_datasets(is_public)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None
        if not labels:
            self._alert("No datasets were found.", title, success=False)
            return None

        index = self._ask_choice(labels, "Select a dataset to open:", title)
        if index is None:
            return None
        return self.open_cloud_dataset_by_id(ids[index], title)

    def open_cloud_dataset_by_id(self, cloud_id: str, title: str) -> Any:
        """Ask for a folder, download CLOUD_ID's documents there, and list it.

        Shared by "Open ... Cloud dataset..." and the cloud dataset browser.
        """
        folder = self._ask_folder("Choose a folder to download the dataset into")
        if not folder:
            return None

        try:
            from ...cloud.orchestration import downloadDataset

            dataset = downloadDataset(cloud_id, folder, sync_files=False, verbose=False)
        except Exception as exc:  # noqa: BLE001
            self._alert(f"Download failed: {exc}", title, success=False)
            return None
        return self.add_user_dataset(dataset)

    def add_user_dataset(self, dataset: Any) -> Any:
        """Add a dataset to the user list, de-duplicated by path, and refresh."""
        if dataset is None:
            return None
        # Adding a dataset again un-hides it if it was removed earlier.
        ident = datasets_model.obj_id(dataset)
        if ident in self.hidden_dataset_ids:
            self.hidden_dataset_ids.remove(ident)
            self.refresh()
        new_path = datasets_model.dataset_path(dataset)
        if new_path and any(datasets_model.dataset_path(d) == new_path for d in self.user_datasets):
            return dataset  # already listed
        self.user_datasets.append(dataset)
        self.refresh()
        return dataset

    def new_session(self) -> Any:
        """Create a new session from a reference and an EMPTY folder.

        Refuses a folder that already holds an NDI session or dataset, so an
        existing object is never written over. A folder of unrecorded type is
        refused too: it might hold something.
        """
        title = "Create new session"
        reference = self._ask_text("Reference (name) for the new session:", title)
        if reference is None:
            return None
        if not reference:
            self._alert("A session reference is required.", title, success=False)
            return None
        folder = self._ask_folder("Choose a folder for the new session")
        if not folder:
            return None

        from ...session.dir import ndi_session_dir

        directory_type = ndi_session_dir.directorytype(folder)
        if directory_type != "none":
            self._alert(occupied_folder_message(directory_type), title, success=False)
            return None
        try:
            session = ndi_session_dir(reference, folder)
        except Exception as exc:  # noqa: BLE001
            self._alert(f"Could not create the session: {exc}", title, success=False)
            return None
        return self.add_user_session(session)

    def open_session(self) -> Any:
        """Open an existing NDI session directory and list it.

        Uses the session picker, which only returns a folder once it is
        confirmed to be a session rather than a dataset -- so this cannot
        open a dataset by mistake.
        """
        title = "Open session"
        from ...util.choose_directory import choose_session

        pathname, _ = choose_session(
            title="Open an NDI session directory", parent=self._parent_widget()
        )
        if not pathname:
            return None
        try:
            from ...session.dir import ndi_session_dir

            session = ndi_session_dir(pathname)
        except Exception as exc:  # noqa: BLE001
            self._alert(f"Could not open the session: {exc}", title, success=False)
            return None
        return self.add_user_session(session)

    def add_user_session(self, session: Any) -> Any:
        """Add a session to the user list, de-duplicated by path, and refresh."""
        if session is None:
            return None
        new_path = datasets_model.session_path(session)
        if new_path and any(datasets_model.session_path(s) == new_path for s in self.user_sessions):
            return session  # already listed
        self.user_sessions.append(session)
        self.refresh()
        return session

    # ------------------------------------------------------------------
    # the small dialogs the flows above need
    # ------------------------------------------------------------------
    def _parent_widget(self) -> Any:
        return getattr(self.navigator, "figure", None)

    def _ask_text(self, prompt: str, title: str, default: str = "") -> str | None:
        """A one-line text prompt. None when cancelled, "" when left blank.

        The two are different and both callers act on the difference:
        cancelling abandons the flow silently, while an empty answer earns a
        "a reference is required" message.
        """
        from PySide6 import QtWidgets

        text, ok = QtWidgets.QInputDialog.getText(
            self._parent_widget(), title, prompt, QtWidgets.QLineEdit.EchoMode.Normal, default
        )
        if not ok:
            return None
        return text.strip()

    def _ask_folder(self, title: str) -> str:
        from PySide6 import QtWidgets

        return QtWidgets.QFileDialog.getExistingDirectory(self._parent_widget(), title)

    def _ask_choice(self, labels: list[str], prompt: str, title: str) -> int | None:
        """Pick one of LABELS. Returns its INDEX, or None when cancelled.

        An index rather than the label, because two cloud datasets may share
        a display label -- the id behind it is what the caller needs, and
        matching back by text would pick the wrong one.

        MATLAB uses ndi.util.ListDialog here; Qt's QInputDialog.getItem is
        the same thing, so that class is not ported.
        """
        from PySide6 import QtWidgets

        choice, ok = QtWidgets.QInputDialog.getItem(
            self._parent_widget(), title, prompt, labels, 0, False
        )
        if not ok:
            return None
        return labels.index(choice)

    # ------------------------------------------------------------------
    # the tree
    # ------------------------------------------------------------------
    def populate_tree(self) -> list[dict[str, Any]]:
        """Rebuild the tree, returning the rows it drew.

        The return value is what makes the tree's CONTENTS checkable without
        inspecting widgets: each row is the label and node payload that was
        rendered, in display order. A tree that lists a session twice or
        labels it with the wrong variable is a wrong row here, not a raised
        error.
        """
        rows = self.tree_rows()
        if self.tree is None:
            return rows

        from PySide6 import QtWidgets

        self.tree.clear()
        for row in rows:
            item = QtWidgets.QTreeWidgetItem([row["label"]])
            item.setData(0, _NODE_ROLE, row["node_data"])
            _set_label_data(item, row)
            for child in row.get("children", ()):
                sub = QtWidgets.QTreeWidgetItem([child["label"]])
                sub.setData(0, _NODE_ROLE, child["node_data"])
                _set_label_data(sub, child)
                item.addChild(sub)
            self.tree.addTopLevelItem(item)
            item.setExpanded(True)
        return rows

    def tree_rows(self) -> list[dict[str, Any]]:
        """The rows the tree should show, top to bottom. No Qt.

        MATLAB's order: the "Unaffiliated sessions" root with its sessions as
        children, then one node per dataset with its sessions as children.
        """
        session_cls, dataset_cls = _model_classes()
        self.ws_var_index = datasets_model.build_workspace_var_index((session_cls, dataset_cls))

        sessions = datasets_model.unaffiliated_sessions(self.user_sessions, session_cls)
        rows: list[dict[str, Any]] = [
            {
                "label": UNAFFILIATED_TEXT,
                "node_data": datasets_model.dataset_node_data(),
                "children": datasets_model.unaffiliated_rows(sessions, self.ws_var_index),
            }
        ]

        for row in datasets_model.dataset_rows(
            self.user_datasets, dataset_cls, None, self.ws_var_index, self.hidden_dataset_ids
        ):
            rows.append(
                {
                    "label": row["label"],
                    "node_data": row["node_data"],
                    "children": row["sessions"],
                    "base_label": row["base_label"],
                    "id": row["id"],
                }
            )
        return rows

    def dataset_nodes(self) -> list[Any]:
        """The top-level tree items that carry a dataset.

        The "Unaffiliated sessions" root is a top-level node too but holds no
        dataset, so a bulk action must not treat it as one.
        """
        if self.tree is None:
            return []
        nodes = []
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            data = item.data(0, _NODE_ROLE) or {}
            if data.get("dataset") is not None:
                nodes.append(item)
        return nodes

    def check_all_cloud_status(self, on_progress: Any = None) -> dict[str, int]:
        """Check every dataset's NDI Cloud status and badge the nodes.

        The bulk action behind the NDI Cloud pane's "C" button. Returns the
        report, which :func:`ndi.gui.nav.datasets_text.cloud_summary_message`
        turns into the sentence shown to the user.
        """
        nodes = self.dataset_nodes()
        datasets = [n.data(0, _NODE_ROLE)["dataset"] for n in nodes]
        report, states = datasets_model.check_all_cloud_status(datasets, on_progress)
        for node, state in zip(nodes, states):
            if state != "unknown":
                self.set_dataset_cloud_state(node, state)
        return report

    # ------------------------------------------------------------------
    # node state and badges
    # ------------------------------------------------------------------
    def set_dataset_cloud_state(self, node: Any, state: str) -> None:
        """Cache STATE on NODE and draw its cloud badge.

        Stored on the node so the menu's enable/disable can read it WITHOUT a
        database query -- which is what keeps opening the menu instant, and
        why the status is computed only on demand rather than during a tree
        build.
        """
        data = dict(node.data(0, _NODE_ROLE) or {})
        data["cloud"] = str(state)
        node.setData(0, _NODE_ROLE, data)
        self._set_icon(node, {"cloud": str(state)})

    def apply_node_status(self, node: Any, status: dict[str, str]) -> None:
        """Store STATUS on NODE and draw its ingestion badge."""
        data = dict(node.data(0, _NODE_ROLE) or {})
        data["status"] = dict(status)
        node.setData(0, _NODE_ROLE, data)
        self._set_icon(node, status)

    def _set_icon(self, node: Any, status: dict[str, str]) -> None:
        path = status_icon(status)
        if not path or node is None:
            return
        from PySide6 import QtGui

        node.setIcon(0, QtGui.QIcon(path))

    # ------------------------------------------------------------------
    # context menus
    # ------------------------------------------------------------------
    def _show_node_menu(self, point: Any) -> None:
        item = self.tree.itemAt(point)
        if item is None:
            return
        menu = self.build_node_menu(item)
        if menu is not None:
            menu.exec(self.tree.viewport().mapToGlobal(point))

    def build_node_menu(self, node: Any) -> Any:
        """The context menu for NODE, or None when it has none.

        Built fresh on each right-click rather than kept per node, which is
        why there is no equivalent of MATLAB's ``clearNodeMenus``: menus
        cannot outlive a tree rebuild if they are never stored.

        Each item captures the NODE it was built for. MATLAB does the same
        deliberately -- a right-click does not reliably commit a tree
        selection before the menu opens, so an action that read "the selected
        node" could act on the wrong one.
        """
        data = node.data(0, _NODE_ROLE) or {}
        kind = data.get("kind")
        if kind == "session":
            return self._session_menu(node)
        if data.get("dataset") is not None:
            return self._dataset_menu(node, data["dataset"])
        if node.text(0) == UNAFFILIATED_TEXT:
            return self._unaffiliated_menu(node)
        return None

    def _session_menu(self, node: Any) -> Any:
        from PySide6 import QtWidgets

        menu = QtWidgets.QMenu(self.tree)

        # "Apps", "Assign to workspace..." then "Session", alphabetical, as
        # MATLAB creates them.
        apps_root = menu.addMenu("Apps")
        for entry in _order_app_menu(session_apps()):
            if entry["kind"] == "app":
                app = entry["apps"]
                apps_root.addAction(entry["label"], lambda a=app, n=node: self.launch_app(a, n))
            else:
                sub = apps_root.addMenu(entry["label"])
                for app in entry["apps"]:
                    sub.addAction(
                        str(app.get("Label", "")),
                        lambda a=app, n=node: self.launch_app(a, n),
                    )

        menu.addAction("Assign to workspace...", lambda: self.assign_session_to_workspace(node))

        session_root = menu.addMenu("Session")
        session_root.addAction("Clear Cache", lambda: self.clear_session_cache(node))
        session_root.addAction("DAQ Systems...", lambda: self.show_daq_systems(node))
        session_root.addAction("Info...", lambda: self.show_session_info(node))
        session_root.addAction("Ingest", lambda: self.ingest_session_node(node))
        session_root.addAction("Ingestion Status", lambda: self.update_session_status(node))
        # "Tables" exposes the session summary tables of ndi.fun.doc_table
        # (VH-Lab/NDI-matlab#1243); see ndi.gui.nav.session_table.
        from .session_table import table_kinds

        tables_root = session_root.addMenu("Tables")
        for info in table_kinds():
            tables_root.addAction(
                info["Label"], lambda k=info["Kind"], n=node: self.show_session_table(n, k)
            )
        return menu

    def _unaffiliated_menu(self, node: Any) -> Any:
        """The root node's menu: create or open a session."""
        from PySide6 import QtWidgets

        menu = QtWidgets.QMenu(self.tree)
        menu.addAction("Create new session...", self.new_session)
        menu.addAction("Open session...", self.open_session)
        return menu

    def _dataset_menu(self, node: Any, dataset: Any) -> Any:
        """Assign / Remove from list, then Cloud: info, upload, comparison.

        The direct sync items (check/download/upload/two-way/mirror) were
        removed with VH-Lab/NDI-matlab#1230: syncing happens only in the Cloud
        comparison window, where both sides are visible first.
        """
        from PySide6 import QtWidgets

        menu = QtWidgets.QMenu(self.tree)
        menu.addAction(
            "Assign to workspace...", lambda: self.assign_to_workspace(dataset, "D", node)
        )
        menu.addAction("Remove from list", lambda: self.remove_dataset_from_list(dataset))
        menu.addSeparator()
        cloud = menu.addMenu("Cloud")

        cloud.addAction("Cloud info...", lambda: self._run_cloud(node, "info", dataset))
        cloud.addSeparator()
        upload_item = cloud.addAction(
            "Upload to Cloud", lambda: self._run_cloud(node, "upload", dataset)
        )
        linked = [cloud.addAction("Cloud comparison...", lambda: self.cloud_compare(dataset))]

        # Grey out the inapplicable items from the state CACHED on the node.
        # No database query on menu open, so opening it stays instant.
        self.update_dataset_menu_enable(node, upload_item, linked)
        return menu

    def remove_dataset_from_list(self, dataset: Any) -> None:
        """Hide DATASET from the tree. Nothing on disk or in the cloud changes.

        MATLAB counterpart: ``datasetsPane/removeDatasetFromList``. The
        dataset leaves the user-added list and its id is remembered, so it
        stays hidden even if a variable or the search path would list it
        again; adding it back with "+" un-hides it.
        """
        ident = datasets_model.obj_id(dataset)
        path = datasets_model.dataset_path(dataset)
        self.user_datasets = [
            d
            for d in self.user_datasets
            if not (
                (ident and datasets_model.obj_id(d) == ident)
                or (path and datasets_model.dataset_path(d) == path)
            )
        ]
        if ident and ident not in self.hidden_dataset_ids:
            self.hidden_dataset_ids.append(ident)
        self.refresh()

    def cloud_compare(self, dataset: Any) -> Any:
        """Open the Cloud comparison window (MATLAB: ``cloudCompare``)."""
        from .cloud_comparison import CloudComparison

        try:
            window = CloudComparison(dataset, parent=self._parent_widget())
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), "Cloud Comparison", success=False)
            return None
        self.open_windows.append(window)
        window.show()
        return window

    def update_dataset_menu_enable(
        self, node: Any, upload_item: Any, linked_items: list[Any]
    ) -> tuple[bool, bool]:
        """Enable the applicable cloud actions from NODE's cached state.

        Until the status has been checked the state is ``"unknown"`` and
        EVERYTHING is enabled -- blocking an action because we have not
        looked yet would stop a user for no reason.
        """
        data = node.data(0, _NODE_ROLE) or {}
        upload_enable, linked_enable = dataset_menu_enable(data.get("cloud", "unknown"))
        if upload_item is not None:
            upload_item.setEnabled(upload_enable)
        for item in linked_items:
            item.setEnabled(linked_enable)
        return upload_enable, linked_enable

    # ------------------------------------------------------------------
    # cloud commands
    # ------------------------------------------------------------------
    def _run_cloud(self, node: Any, action: str, dataset: Any) -> Any:
        if action == "info":
            return self._report_cloud_info(node, dataset, datasets_cloud.cloud_info(dataset))
        if action != "upload":
            raise ValueError(f"Unknown cloud action {action!r}.")
        title = "Upload to Cloud"
        try:
            organizations = self._upload_organizations()
            if not organizations:
                self._alert(
                    "Your NDI Cloud account does not belong to any organizations.",
                    title,
                    success=False,
                )
                return None
            upload_arguments = self._ask_upload_options(
                datasets_model.dataset_label(dataset), organizations
            )
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None
        if upload_arguments is None:
            return None
        result = datasets_cloud.upload_dataset(
            dataset,
            organization_chooser=lambda labels, prompt: self._ask_choice(
                labels, prompt, "Select organization"
            ),
            **upload_arguments,
        )
        return self._report(node, result)

    def _upload_organizations(self) -> list[dict[str, Any]]:
        """The user's organizations, marked for the upload options window.

        The list is asked from the server, since the user may have joined an
        organization since login; if that fails, the list cached at login is
        used. An administrator can upload to any organization they belong to,
        so for one every organization is marked as allowing upload (the
        server is asked whether the user is one only when some organization
        is not already marked).
        """
        from ...cloud import internal
        from .upload_options_dialog import UploadOptionsDialog

        try:
            organizations = internal.getOrganizations(refresh=True)
        except Exception:  # noqa: BLE001 - fall back to the list cached at login
            organizations = internal.getOrganizations()
        if not organizations:
            return []
        is_admin = (
            not all(bool(o.get("canUploadDataset")) for o in organizations)
            and internal.userIsAdmin()
        )
        return UploadOptionsDialog.upload_organizations(organizations, is_admin)

    def _ask_upload_options(
        self, dataset_name: str, organizations: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Show the upload options window. The upload arguments, or None if cancelled."""
        from .upload_options_dialog import UploadOptionsDialog

        return UploadOptionsDialog.ask(dataset_name, organizations, parent=self._parent_widget())

    def _report_cloud_info(self, node: Any, dataset: Any, result: Any) -> Any:
        """Show "Cloud info..." in its own window: name, local path, cloud id.

        Each value has a Copy button (the id's is disabled when the dataset is
        not in the cloud). A failed check is reported as an ordinary alert,
        since there is no status to show.
        """
        if not result.ok:
            return self._report(node, result)
        if result.state is not None and node is not None:
            self.set_dataset_cloud_state(node, result.state)
        from .cloud_info_dialog import CloudInfoDialog

        try:
            dialog = CloudInfoDialog(
                result.state == "incloud",
                result.cloud_dataset_id,
                dataset_name=datasets_model.dataset_label(dataset),
                local_path=datasets_model.dataset_path(dataset),
                parent=self._parent_widget(),
            )
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), result.title, success=False)
            return result
        self.open_windows.append(dialog)
        dialog.show()
        return result

    def _report(self, node: Any, result: Any) -> Any:
        """Show a cloud action's outcome and record any state it established."""
        if result is None:
            return None
        if result.state is not None and node is not None:
            self.set_dataset_cloud_state(node, result.state)
        self._alert(result.message, result.title, success=result.ok)
        return result

    # ------------------------------------------------------------------
    # session node actions
    # ------------------------------------------------------------------
    def launch_app(self, app: dict[str, Any], node: Any) -> None:
        """Resolve NODE's session and start the chosen app.

        The app object is kept, where MATLAB may discard it: a MATLAB app
        stays alive because its figure holds it through guidata, while a
        Python app that nothing references can be collected -- taking its
        window with it -- as soon as this method returns.
        """
        title = str(app.get("Label", "App"))
        session = self._resolve_or_report(node, title)
        if session is None:
            return
        try:
            opened = app["Launch"](session)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return
        if opened is not None:
            self.launched_apps.append(opened)

    def clear_session_cache(self, node: Any) -> bool:
        """Clear the cache of NODE's session.

        Note that clearing a session cache also clears the global memoized
        function caches, so this frees session-scoped data such as epoch
        tables too.
        """
        title = "Clear Cache"
        session = self._resolve_or_report(node, title)
        if session is None:
            return False
        try:
            session.cache.clear()
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return False
        self._alert("The session cache was cleared.", title, success=True)
        return True

    def show_daq_systems(self, node: Any) -> Any:
        """Open the DAQ system browser for NODE's session."""
        title = "DAQ Systems"
        session = self._resolve_or_report(node, title)
        if session is None:
            return None
        from .daq_system_browser import DaqSystemBrowser

        try:
            browser = DaqSystemBrowser(session)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None
        self.open_windows.append(browser)
        browser.show()
        return browser

    def show_session_table(self, node: Any, kind: str) -> Any:
        """Build one summary table of NODE's session and show it.

        KIND is a kind from :func:`ndi.gui.nav.session_table.table_kinds`
        (``element``, ``epoch``, ``probe``, ``subject`` or ``treatment``).
        """
        from .session_table import SessionTable, kind_info

        title = kind_info(kind)["Title"]
        session = self._resolve_or_report(node, title)
        if session is None:
            return None
        try:
            window = SessionTable(session, kind)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None
        self.open_windows.append(window)
        window.show()
        return window

    def assign_session_to_workspace(self, node: Any) -> str | None:
        """Put NODE's session in a workspace variable (default ``S``).

        A session inside a dataset is opened first.
        """
        session = self._resolve_or_report(node, "Assign to workspace")
        if session is None:
            return None
        return self.assign_to_workspace(session, "S", node)

    def assign_to_workspace(
        self, value: Any, default_name: str, node: Any = None, name: str | None = None
    ) -> str | None:
        """Assign VALUE to a variable in the user's workspace.

        MATLAB counterpart: ``assignToWorkspace``, which uses ``assignin('base',
        ...)``; here the workspace is ``__main__``'s globals, the same
        namespace the tree scans for its labels (see
        :data:`ndi.gui.nav.datasets_model.WORKSPACE_MODULE`).

        Asks for a name (DEFAULT_NAME, e.g. ``D`` or ``S``) unless NAME is
        given, checks it is a valid variable name, confirms before replacing
        an existing variable, and assigns. The tree labels are then updated
        in place (:meth:`relabel_nodes`), which keeps expansion and badges.
        Returns the name assigned, or None when nothing was.
        """
        title = "Assign to workspace"
        if name is None:
            name = self._ask_text("Workspace variable name:", title, default_name)
            if name is None:
                return None  # cancelled
        message = workspace_name_error(name)
        if message:
            self._alert(message, title, success=False)
            return None
        if datasets_model.workspace_has_var(name) and not self._confirm(
            title,
            f'The workspace already has a variable "{name}". Replace it?',
            accept="Replace",
        ):
            return None
        try:
            datasets_model.assign_workspace_var(name, value)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None
        self.relabel_nodes()
        return name

    def relabel_nodes(self) -> None:
        """Refresh the workspace-variable names on every node's label.

        Re-indexes the workspace and recomputes each label from the base
        label and id stored on the node, without rebuilding the tree.
        """
        session_cls, dataset_cls = _model_classes()
        self.ws_var_index = datasets_model.build_workspace_var_index((session_cls, dataset_cls))
        if self.tree is None:
            return
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for item in [top] + [top.child(j) for j in range(top.childCount())]:
                stored = item.data(0, _LABEL_ROLE)
                if isinstance(stored, (list, tuple)) and len(stored) == 2:
                    base, identifier = stored
                    item.setText(
                        0,
                        datasets_model.decorate_with_workspace_vars(
                            base, identifier, self.ws_var_index
                        ),
                    )

    def show_session_info(self, node: Any) -> Any:
        """Open the vital-statistics window for NODE's session."""
        title = "Session Info"
        session = self._resolve_or_report(node, title)
        if session is None:
            return None
        from .session_info import SessionInfo

        try:
            return SessionInfo(session)
        except Exception as exc:  # noqa: BLE001
            self._alert(str(exc), title, success=False)
            return None

    def ingest_session_node(self, node: Any) -> bool:
        """Ingest NODE's session's raw data, after confirming.

        Scope note, as in MATLAB: this is SESSION-level ingestion (raw data
        into the database). Converting a linked session to an ingested one
        inside a dataset is a different operation with its own confirmation
        and disk-space caveats, and is deliberately not reachable from here.
        """
        title = "Ingest session"
        session = self._resolve_or_report(node, "Ingest")
        if session is None:
            return False
        if not self._confirm(
            title,
            "Ingest this session's raw data into the database? " "This may take a while.",
            accept="Ingest",
        ):
            return False

        ok = True
        try:
            ok, message = session.ingest()
            if not ok:
                self._alert(f"Ingestion did not complete: {message}", title, success=False)
        except Exception as exc:  # noqa: BLE001
            ok = False
            self._alert(str(exc), title, success=False)

        # The badge is refreshed either way: a partial ingestion still
        # changes the state, and leaving a stale badge would be worse than
        # showing the new one alongside the error.
        self.update_session_status(node)
        return ok

    def update_session_status(self, node: Any) -> dict[str, str]:
        """Recompute NODE's ingestion badge, on demand.

        Status is only ever computed here, never during a tree build, so
        listing sessions stays cheap; a node shows a badge only once the user
        has asked for its status or ingested it.
        """
        title = "Ingestion Status"
        data = node.data(0, _NODE_ROLE) or {}
        session = self._resolve_or_report(node, title)
        if session is None:
            return dict(datasets_model.UNKNOWN_STATUS)

        status, error = datasets_model.compute_session_status(session, data)
        self.apply_node_status(node, status)
        if error is not None:
            self._alert(
                "Could not determine the ingestion status of this session: " f"{error}",
                title,
                success=False,
            )
        return status

    def _resolve_or_report(self, node: Any, title: str) -> Any:
        session = datasets_model.resolve_session(node.data(0, _NODE_ROLE) or {})
        if session is None:
            self._alert("Could not open the session for this node.", title, success=False)
        return session

    # ------------------------------------------------------------------
    # dialogs, routed through the navigator
    # ------------------------------------------------------------------
    def _alert(self, message: str, title: str, *, success: bool) -> None:
        if self.navigator is None:
            return
        alert = getattr(self.navigator, "alert", None)
        if callable(alert):
            alert(message, title, success=success)

    def _confirm(self, title: str, prompt: str, *, accept: str) -> bool:
        """Ask the user to confirm a destructive or long action.

        Defaults to CANCEL, as MATLAB does: the default button on a dialog
        that can delete documents or run for a long time must not be the one
        that proceeds.
        """
        if self.navigator is None or getattr(self.navigator, "figure", None) is None:
            return False
        from PySide6 import QtWidgets

        box = QtWidgets.QMessageBox(self.navigator.figure)
        box.setWindowTitle(title)
        box.setText(prompt)
        box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        go = box.addButton(accept, QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is go


def _order_app_menu(apps: Any) -> list[dict[str, Any]]:
    from .datasets_text import order_app_menu

    return order_app_menu(apps)


def _model_classes() -> tuple[type, type]:
    """The session and dataset classes the workspace scan looks for."""
    from ...dataset import _DatasetBase
    from ...session.session_base import ndi_session

    # The BASE classes on both sides: ndi.dataset.ndi_dataset is an alias for
    # the directory-backed subclass, so scanning for it would miss any other
    # dataset kind a user holds.
    return ndi_session, _DatasetBase


#: Qt item-data role holding a node's payload dict. 32 is Qt.UserRole; the
#: literal avoids importing Qt just to name a constant in a module that is
#: otherwise importable without a display.
_NODE_ROLE = 32

#: Qt item-data role holding a node's ``(base label, id)``, from which
#: :meth:`DatasetsPane.relabel_nodes` recomputes the label in place.
_LABEL_ROLE = 33


def _set_label_data(item: Any, row: dict[str, Any]) -> None:
    """Store ROW's base label and id on ITEM, when the row carries them."""
    if "base_label" in row:
        item.setData(0, _LABEL_ROLE, [str(row["base_label"]), str(row.get("id", "") or "")])
