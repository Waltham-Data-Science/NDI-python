"""ndi.cloud.admin.crossref.licenseUrl and convertLicense.

MATLAB counterpart: ``+ndi/+cloud/+admin/+crossref/+conversion/licenseUrl.m``
(tests: ``tests/+ndi/+unittest/+cloud/+admin/licenseUrlTest.m``), with the same
names and web pages as that test.
"""

from __future__ import annotations

import pytest

from ndi.cloud.admin.crossref import convertLicense, licenseUrl

CC_BY = "https://creativecommons.org/licenses/by/4.0/"


@pytest.mark.parametrize(
    "name",
    [
        "CC-BY-4.0",
        "CC-BY 4.0",
        "CC BY 4.0",
        "cc-by-4.0",
        "ccBy4_0",
        "Creative Commons Attribution 4.0 International",
    ],
)
def test_cc_by_however_written(name):
    assert licenseUrl(name) == CC_BY


@pytest.mark.parametrize(
    ("name", "url"),
    [
        ("ccByNcSa4_0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
        ("CC-BY-NC-SA-4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
        (
            "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        ),
        ("CC-BY-SA-4.0", "https://creativecommons.org/licenses/by-sa/4.0/"),
        ("CC-BY-NC-4.0", "https://creativecommons.org/licenses/by-nc/4.0/"),
        ("CC-BY-ND-4.0", "https://creativecommons.org/licenses/by-nd/4.0/"),
        ("CC-BY-NC-ND-4.0", "https://creativecommons.org/licenses/by-nc-nd/4.0/"),
        ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    ],
)
def test_other_creative_commons_licenses(name, url):
    assert licenseUrl(name) == url


def test_a_license_python_does_not_know_has_no_url():
    # MATLAB asks the openMINDS license list here; Python has none.
    assert licenseUrl("MIT") == ""


class TestConvertLicense:
    def test_no_license(self):
        assert convertLicense({}) == {}
        assert convertLicense({"license": ""}) == {}

    def test_name_only(self):
        assert convertLicense({"license": "ccBy4_0"}) == {"name": "ccBy4_0", "url": CC_BY}

    def test_a_given_url_is_kept(self):
        given = {"license": {"name": "CC-BY-4.0", "url": "https://example.org/license"}}
        assert convertLicense(given)["url"] == "https://example.org/license"

    def test_webpage_is_read_as_the_url(self):
        given = {"license": {"name": "Custom", "webpage": "https://example.org/custom"}}
        assert convertLicense(given) == {"name": "Custom", "url": "https://example.org/custom"}
