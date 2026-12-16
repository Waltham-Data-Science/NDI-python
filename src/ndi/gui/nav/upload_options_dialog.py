"""ndi.gui.nav.upload_options_dialog - the options of "Upload to Cloud".

MATLAB counterpart: ``src/ndi/+ndi/+gui/+nav/uploadOptionsDialog.m`` (tests:
``tests/+ndi/+unittest/+gui/+nav/uploadOptionsDialog_test.m``)

Before the navigator uploads a dataset it asks, in one window:

* which of the user's organizations the dataset goes to. Every organization
  is listed; one that NDI Cloud says does not allow dataset upload is marked
  "(upload may not be allowed)" and can still be chosen, with a warning;
* the dataset's name on NDI Cloud (the dataset's reference by default);
* whether to upload as a new cloud dataset even if it was uploaded before;
* whether files go in batches (zip files) or one at a time;
* whether to print progress.

What the window DECIDES -- whether "Upload" is available, what the message
says, the arguments for :func:`ndi.cloud.orchestration.uploadDataset` -- is in
the static methods, which need no display and are tested on their own;
:meth:`UploadOptionsDialog.build` only lays the widgets out.

Python-specific Notes:
    MATLAB's window has one more option, "Skip the metadata editor metadata".
    Python's uploadDataset never builds the remote dataset's metadata from the
    metadata editor documents: it always creates the remote dataset with only
    a name, which is what MATLAB does when that box is checked (its default).
    So the box is absent here and a dataset name is always required.
"""

from __future__ import annotations

from typing import Any

from ..cloud_colors import cloud_colors, rgb_to_hex

__all__ = ["UploadOptionsDialog"]

#: Appended to the label of an organization whose canUploadDataset is false.
MAY_NOT_BE_ALLOWED = " (upload may not be allowed)"

#: The file upload choices: (label, value for uploadDataset's file_upload_strategy).
STRATEGIES = (
    ("In batches (zip files; recommended)", "batch"),
    ("One file at a time", "serial"),
)


class UploadOptionsDialog:
    """The "Upload to Cloud" options window for one dataset.

    Args:
        dataset_name: The name offered for the dataset on NDI Cloud.
        organizations: The user's organizations, as
            :func:`ndi.cloud.internal.getOrganizations` returns them: dicts
            with ``id``, ``name`` and ``canUploadDataset``. Must not be empty.
        parent: The parent widget.
        build: False makes the object without a window (for tests of state).
    """

    def __init__(
        self,
        dataset_name: str,
        organizations: list[dict[str, Any]],
        *,
        parent: Any = None,
        build: bool = True,
    ):
        if not organizations:
            raise ValueError("There is no organization to upload to.")
        self.organizations = [dict(o) for o in organizations]
        self.dataset_name = str(dataset_name or "")
        self.accepted = False
        self.figure: Any = None
        self.organization_drop_down: Any = None
        self.name_field: Any = None
        self.upload_as_new_check_box: Any = None
        self.strategy_drop_down: Any = None
        self.verbose_check_box: Any = None
        self.message_label: Any = None
        self.upload_button: Any = None
        self.cancel_button: Any = None
        if build:
            self.build(parent)
            self.refresh()

    # ------------------------------------------------------------------
    # what the window decides -- no Qt
    # ------------------------------------------------------------------
    @staticmethod
    def upload_organizations(
        organizations: list[dict[str, Any]], is_admin: bool
    ) -> list[dict[str, Any]]:
        """ORGANIZATIONS as the window should mark them for this user.

        NDI Cloud lets an administrator create datasets in any organization
        they belong to, whatever its canUploadDataset says, so for an
        administrator every organization is marked as allowing upload.
        Returns copies; the input is not changed.
        """
        marked = [dict(o) for o in organizations]
        if is_admin:
            for o in marked:
                o["canUploadDataset"] = True
        return marked

    @staticmethod
    def organization_items(organizations: list[dict[str, Any]]) -> list[str]:
        """The label of each organization in the list, in order."""
        from ...cloud.ui.dialog import organizationLabels

        labels = organizationLabels(
            [o.get("name", "") for o in organizations], [o.get("id", "") for o in organizations]
        )
        return [
            label if o.get("canUploadDataset") else label + MAY_NOT_BE_ALLOWED
            for label, o in zip(labels, organizations)
        ]

    @staticmethod
    def first_choice(organizations: list[dict[str, Any]]) -> int:
        """Index (0-based) of the organization the window starts on.

        The first one that allows dataset upload, or the first one if none does.
        """
        for index, o in enumerate(organizations):
            if o.get("canUploadDataset"):
                return index
        return 0

    @staticmethod
    def problem(state: dict[str, Any]) -> str:
        """Why "Upload" is not available for STATE, or '' if it is."""
        if not state.get("organization_id"):
            return "Choose an organization."
        if not str(state.get("remote_name", "")).strip():
            return "Enter a dataset name."
        return ""

    @staticmethod
    def note(state: dict[str, Any]) -> str:
        """A warning that does not block the upload, or ''."""
        if state.get("organization_id") and not state.get("organization_can_upload"):
            return (
                "NDI Cloud lists this organization as not allowing dataset upload, "
                "so the upload will probably be refused."
            )
        return ""

    @staticmethod
    def upload_arguments(state: dict[str, Any]) -> dict[str, Any]:
        """STATE as keyword arguments of ndi.cloud.orchestration.uploadDataset."""
        return {
            "organization_id": state["organization_id"],
            "remote_name": state["remote_name"],
            "upload_as_new": bool(state["upload_as_new"]),
            "file_upload_strategy": state["file_upload_strategy"],
            "verbose": bool(state["verbose"]),
        }

    def can_upload(self, organization_id: str) -> bool:
        """Whether the organization with this id is marked as allowing upload."""
        matches = [o for o in self.organizations if o.get("id") == organization_id]
        return bool(matches) and all(bool(o.get("canUploadDataset")) for o in matches)

    # ------------------------------------------------------------------
    # the window's state
    # ------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        """What the window currently holds."""
        if self.figure is None:
            organization_id = str(
                self.organizations[self.first_choice(self.organizations)].get("id", "")
            )
            name = self.dataset_name.strip()
            upload_as_new, strategy, verbose = False, STRATEGIES[0][1], False
        else:
            organization_id = str(self.organization_drop_down.currentData() or "")
            name = self.name_field.text().strip()
            upload_as_new = self.upload_as_new_check_box.isChecked()
            strategy = str(self.strategy_drop_down.currentData())
            verbose = self.verbose_check_box.isChecked()
        return {
            "organization_id": organization_id,
            "organization_can_upload": self.can_upload(organization_id),
            "remote_name": name,
            "upload_as_new": bool(upload_as_new),
            "file_upload_strategy": strategy,
            "verbose": bool(verbose),
        }

    def refresh(self) -> None:
        """Bring the "Upload" button and the message in line with the state."""
        self.show_message(self.state())

    def show_message(self, state: dict[str, Any]) -> None:
        message = self.problem(state)
        if self.upload_button is not None:
            self.upload_button.setEnabled(not message)
        if not message:
            message = self.note(state)
        if self.message_label is not None:
            self.message_label.setText(message)

    def accept(self) -> None:
        """ "Upload" was pressed. Ignored while there is a problem."""
        if self.problem(self.state()):
            return
        self.accepted = True
        if self.figure is not None:
            self.figure.accept()

    def cancel(self) -> None:
        self.accepted = False
        if self.figure is not None:
            self.figure.reject()

    # ------------------------------------------------------------------
    # Qt
    # ------------------------------------------------------------------
    def build(self, parent: Any = None) -> Any:
        """Create the window."""
        from .._qt_helpers import get_or_create_app, require_qt

        require_qt()
        get_or_create_app()
        from PySide6 import QtWidgets

        c = cloud_colors()
        navy = rgb_to_hex(c.dark_blue)
        white = rgb_to_hex(c.white)
        light = rgb_to_hex(c.light_blue)
        off_white = rgb_to_hex(c.off_white)

        self.figure = QtWidgets.QDialog(parent)
        self.figure.setWindowTitle("Upload to Cloud")
        self.figure.setObjectName("ndiNavigatorUploadOptions")
        self.figure.setModal(True)
        self.figure.setStyleSheet(
            f"QDialog {{ background-color: {off_white}; }}"
            f" QLabel, QCheckBox {{ color: {navy}; }}"
        )
        self.figure.resize(560, 310)

        layout = QtWidgets.QGridLayout(self.figure)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setVerticalSpacing(10)

        def label(row: int, text: str) -> None:
            item = QtWidgets.QLabel(text)
            item.setStyleSheet(f"color: {navy}; font-weight: bold;")
            layout.addWidget(item, row, 0)

        label(0, "Organization:")
        self.organization_drop_down = QtWidgets.QComboBox()
        self.organization_drop_down.setObjectName("ndiUploadOrganization")
        for text, o in zip(self.organization_items(self.organizations), self.organizations):
            self.organization_drop_down.addItem(text, str(o.get("id", "")))
        self.organization_drop_down.setCurrentIndex(self.first_choice(self.organizations))
        self.organization_drop_down.currentIndexChanged.connect(lambda *_: self.refresh())
        layout.addWidget(self.organization_drop_down, 0, 1, 1, 2)

        label(1, "Dataset name on NDI Cloud:")
        self.name_field = QtWidgets.QLineEdit(self.dataset_name)
        self.name_field.setObjectName("ndiUploadDatasetName")
        self.name_field.textChanged.connect(lambda *_: self.refresh())
        layout.addWidget(self.name_field, 1, 1, 1, 2)

        self.upload_as_new_check_box = QtWidgets.QCheckBox(
            "Upload as a new cloud dataset, even if this one was uploaded before"
        )
        self.upload_as_new_check_box.setObjectName("ndiUploadAsNew")
        layout.addWidget(self.upload_as_new_check_box, 2, 0, 1, 3)

        label(3, "File upload:")
        self.strategy_drop_down = QtWidgets.QComboBox()
        self.strategy_drop_down.setObjectName("ndiUploadStrategy")
        for text, value in STRATEGIES:
            self.strategy_drop_down.addItem(text, value)
        layout.addWidget(self.strategy_drop_down, 3, 1, 1, 2)

        self.verbose_check_box = QtWidgets.QCheckBox("Print progress in the console")
        self.verbose_check_box.setObjectName("ndiUploadVerbose")
        layout.addWidget(self.verbose_check_box, 4, 0, 1, 3)

        self.message_label = QtWidgets.QLabel("")
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet("color: #bf1a1a;")
        layout.addWidget(self.message_label, 5, 0, 1, 3)
        layout.setRowStretch(5, 1)

        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setObjectName("ndiUploadCancel")
        self.cancel_button.setStyleSheet(f"background-color: {light}; color: {navy};")
        self.cancel_button.clicked.connect(self.cancel)
        layout.addWidget(self.cancel_button, 6, 1)

        self.upload_button = QtWidgets.QPushButton("Upload")
        self.upload_button.setObjectName("ndiUploadAccept")
        self.upload_button.setStyleSheet(
            f"QPushButton {{ background-color: {navy}; color: {white}; }}"
            " QPushButton:disabled { background-color: #9aa3b5; }"
        )
        self.upload_button.setDefault(True)
        self.upload_button.clicked.connect(self.accept)
        layout.addWidget(self.upload_button, 6, 2)

        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 1)
        return self.figure

    @classmethod
    def ask(
        cls,
        dataset_name: str,
        organizations: list[dict[str, Any]],
        *,
        parent: Any = None,
    ) -> dict[str, Any] | None:
        """Show the window and wait. The upload arguments, or None if cancelled."""
        dialog = cls(dataset_name, organizations, parent=parent)
        dialog.figure.exec()
        if not dialog.accepted:
            return None
        return cls.upload_arguments(dialog.state())

    def __repr__(self) -> str:
        return (
            f"UploadOptionsDialog(dataset_name={self.dataset_name!r}, "
            f"organizations={len(self.organizations)})"
        )
