"""ndi.gui.nav.upload_options_dialog against MATLAB's uploadOptionsDialog.

MATLAB counterpart: ``src/ndi/+ndi/+gui/+nav/uploadOptionsDialog.m`` (tests:
``tests/+ndi/+unittest/+gui/+nav/uploadOptionsDialog_test.m``)

What the window decides is in static methods and tested everywhere; the
window itself is built under the offscreen platform and skips without
PySide6. Python's window has no "Skip the metadata editor metadata" box (see
the module), so MATLAB's tests of that box have no counterpart here.
"""

from __future__ import annotations

import os

import pytest

from ndi.gui.nav import datasets_cloud as dc
from ndi.gui.nav.datasets_pane import DatasetsPane
from ndi.gui.nav.upload_options_dialog import UploadOptionsDialog

D = UploadOptionsDialog


def organizations():
    return [
        {"id": "org1", "name": "Lab One", "canUploadDataset": True},
        {"id": "org2", "name": "Lab Two", "canUploadDataset": False},
    ]


def state(**changes):
    s = {
        "organization_id": "org1",
        "organization_can_upload": True,
        "remote_name": "myds",
        "upload_as_new": False,
        "file_upload_strategy": "batch",
        "verbose": False,
    }
    s.update(changes)
    return s


class TestWhatItDecides:
    def test_upload_organizations(self):
        orgs = organizations()
        marked = D.upload_organizations(orgs, False)
        assert [o["id"] for o in marked] == ["org1", "org2"]
        assert [o["canUploadDataset"] for o in marked] == [True, False]
        marked = D.upload_organizations(orgs, True)
        assert [o["canUploadDataset"] for o in marked] == [True, True]
        # the caller's list is not changed
        assert orgs[1]["canUploadDataset"] is False

    def test_organization_items(self):
        labels = D.organization_items(organizations())
        assert labels[0] == "Lab One"
        assert labels[1] == "Lab Two (upload may not be allowed)"

    def test_first_choice_is_an_organization_that_allows_upload(self):
        orgs = organizations()
        assert D.first_choice(orgs) == 0
        assert D.first_choice(orgs[::-1]) == 1
        assert D.first_choice([orgs[1]]) == 0

    def test_problem_and_note(self):
        assert D.problem(state()) == ""
        assert "dataset name" in D.problem(state(remote_name="  "))
        s = state(organization_can_upload=False)
        assert D.problem(s) == ""
        assert "not allowing dataset upload" in D.note(s)
        assert D.note(state()) == ""
        assert "Choose an organization" in D.problem(state(organization_id=""))

    def test_upload_arguments(self):
        assert D.upload_arguments(state(upload_as_new=True, file_upload_strategy="serial")) == {
            "organization_id": "org1",
            "remote_name": "myds",
            "upload_as_new": True,
            "file_upload_strategy": "serial",
            "verbose": False,
        }

    def test_upload_arguments_are_arguments_of_uploadDataset(self):
        import inspect

        from ndi.cloud.orchestration import uploadDataset

        parameters = inspect.signature(uploadDataset).parameters
        assert set(D.upload_arguments(state())) <= set(parameters)

    def test_no_organizations_is_an_error(self):
        with pytest.raises(ValueError, match="no organization"):
            D("myds", [], build=False)

    def test_state_without_a_window(self):
        d = D("myds", organizations()[::-1], build=False)
        s = d.state()
        assert s["organization_id"] == "org1"
        assert s["organization_can_upload"] is True
        assert s["remote_name"] == "myds"
        assert d.can_upload("org2") is False
        assert d.can_upload("nosuch") is False


class TestTheUploadAction:
    """datasets_cloud.upload_dataset and the pane's "Upload to Cloud"."""

    def test_arguments_reach_uploadDataset(self, monkeypatch):
        import ndi.cloud.orchestration as orch

        seen = {}

        def fake(ds, **kw):
            seen.update(kw)
            return True, "cid", ""

        monkeypatch.setattr(orch, "uploadDataset", fake)
        r = dc.upload_dataset(object(), **D.upload_arguments(state(verbose=True)))
        assert r.ok
        assert seen["organization_id"] == "org1"
        assert seen["remote_name"] == "myds"
        assert seen["verbose"] is True

    def test_verbose_defaults_to_false(self, monkeypatch):
        import ndi.cloud.orchestration as orch

        seen = {}
        monkeypatch.setattr(
            orch, "uploadDataset", lambda ds, **kw: (seen.update(kw), (True, "c", ""))[1]
        )
        dc.upload_dataset(object())
        assert seen["verbose"] is False

    class Navigator:
        figure = None

        def __init__(self):
            self.alerts = []

        def alert(self, message, title, *, success):
            self.alerts.append((message, title, success))

    class Dataset:
        reference = "myds"

    def pane(self, monkeypatch, organizations_, answer, *, is_admin=False):
        from ndi.cloud import internal

        pane = DatasetsPane.__new__(DatasetsPane)
        pane.navigator = self.Navigator()
        calls = {"refresh": [], "asked": [], "uploaded": []}

        def get(*, refresh=False, client=None):
            calls["refresh"].append(refresh)
            return [dict(o) for o in organizations_]

        monkeypatch.setattr(internal, "getOrganizations", get)
        monkeypatch.setattr(internal, "userIsAdmin", lambda **kw: is_admin)

        def ask(name, orgs):
            calls["asked"].append((name, orgs))
            return answer

        pane._ask_upload_options = ask

        def upload(dataset, organization_chooser=None, **kw):
            calls["uploaded"].append(kw)
            return dc.CloudActionResult(True, "Upload to Cloud", "done", "success", None)

        monkeypatch.setattr(dc, "upload_dataset", upload)
        return pane, calls

    def test_asks_then_uploads_with_the_answer(self, monkeypatch):
        answer = D.upload_arguments(state())
        pane, calls = self.pane(monkeypatch, organizations(), answer)
        result = pane._run_cloud(None, "upload", self.Dataset())
        assert result.ok
        assert calls["refresh"] == [True]
        name, orgs = calls["asked"][0]
        assert name == "myds"
        assert [o["canUploadDataset"] for o in orgs] == [True, False]
        assert calls["uploaded"] == [answer]

    def test_cancel_uploads_nothing(self, monkeypatch):
        pane, calls = self.pane(monkeypatch, organizations(), None)
        assert pane._run_cloud(None, "upload", self.Dataset()) is None
        assert calls["uploaded"] == []
        assert pane.navigator.alerts == []

    def test_no_organizations_is_reported(self, monkeypatch):
        pane, calls = self.pane(monkeypatch, [], None)
        assert pane._run_cloud(None, "upload", self.Dataset()) is None
        assert calls["asked"] == []
        assert "does not belong to any organizations" in pane.navigator.alerts[0][0]

    def test_an_administrator_can_upload_anywhere(self, monkeypatch):
        pane, calls = self.pane(monkeypatch, organizations(), None, is_admin=True)
        pane._run_cloud(None, "upload", self.Dataset())
        _, orgs = calls["asked"][0]
        assert [o["canUploadDataset"] for o in orgs] == [True, True]

    def test_cached_list_when_the_server_cannot_be_asked(self, monkeypatch):
        from ndi.cloud import internal

        pane, calls = self.pane(monkeypatch, organizations(), None)

        def get(*, refresh=False, client=None):
            calls["refresh"].append(refresh)
            if refresh:
                raise RuntimeError("offline")
            return organizations()

        monkeypatch.setattr(internal, "getOrganizations", get)
        pane._run_cloud(None, "upload", self.Dataset())
        assert calls["refresh"] == [True, False]
        assert len(calls["asked"]) == 1


class TestTheWindow:
    @pytest.fixture(autouse=True)
    def offscreen(self, monkeypatch):
        pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
        monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    def test_lists_every_organization(self):
        d = D("myds", organizations())
        assert d.organization_drop_down.count() == 2
        d.organization_drop_down.setCurrentIndex(1)
        assert d.upload_button.isEnabled()
        assert "not allowing dataset upload" in d.message_label.text()
        s = d.state()
        assert s["organization_id"] == "org2"
        assert s["organization_can_upload"] is False

    def test_starts_on_an_organization_that_allows_upload(self):
        d = D("myds", organizations()[::-1])
        assert d.state()["organization_id"] == "org1"

    def test_defaults(self):
        d = D("myds", organizations())
        assert d.state() == state()
        assert d.upload_button.isEnabled()
        assert d.message_label.text() == ""
        assert d.figure.objectName() == "ndiNavigatorUploadOptions"

    def test_needs_a_name(self):
        d = D("", organizations())
        assert not d.upload_button.isEnabled()
        assert "dataset name" in d.message_label.text()
        d.name_field.setText("something")
        assert d.upload_button.isEnabled()
        d.accepted = False
        d.name_field.setText("   ")
        d.accept()
        assert d.accepted is False

    def test_options_reach_the_arguments(self):
        d = D("myds", organizations())
        d.upload_as_new_check_box.setChecked(True)
        d.strategy_drop_down.setCurrentIndex(1)
        d.verbose_check_box.setChecked(True)
        d.name_field.setText("  other name ")
        assert D.upload_arguments(d.state()) == {
            "organization_id": "org1",
            "remote_name": "other name",
            "upload_as_new": True,
            "file_upload_strategy": "serial",
            "verbose": True,
        }

    def test_accept_and_cancel(self):
        d = D("myds", organizations())
        assert d.accepted is False
        d.accept()
        assert d.accepted is True
        d.cancel()
        assert d.accepted is False
