"""ndi.daq.metadatareader.NewStimStims against saved NewStim objects.

``testImageNameParameters`` of NDI-matlab
tests/+ndi/+unittest/+setup/+daq/vhprojectorSpike2Test.m is ported here. The
other tests write .mat files that hold MATLAB objects, as NewStim saves them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.io import savemat
from scipy.io.matlab import MatlabObject

from ndi.daq.metadatareader import ndi_daq_metadatareader_NewStimStims as NewStimStims


def obj(classname, **fields):
    a = np.empty((1, 1), dtype=[(k, object) for k in fields])
    for k, v in fields.items():
        a[0, 0][k] = v
    return MatlabObject(a, classname)


def cell(*values):
    c = np.empty((1, len(values)), dtype=object)
    for i, v in enumerate(values):
        c[0, i] = v
    return c


BASE = obj("stimulus", loaded=0.0, displaystruct=np.zeros((0, 0)), displayprefs=np.zeros((0, 0)))


def grating(angle, **extra):
    params = {
        "angle": float(angle),
        "contrast": 0.5,
        "rect": np.array([[0.0, 0.0, 800.0, 600.0]]),
        "windowShape": 0.0,
        "dispprefs": cell("BGpretime", 0.5),
        **extra,
    }
    return obj("periodicstim", PSparams=params, stimulus=BASE)


def script(*stims):
    return obj("stimscript", displayMethod=0.0, displayOrder=np.array([1.0]), Stims=cell(*stims))


def save(path, the_script):
    savemat(str(path), {"saveScript": the_script, "MTI2": cell(), "start": 0.0})
    return str(path)


def test_grating_parameters(tmp_path):
    f = save(tmp_path / "stims.mat", script(grating(30), grating(60)))
    p = NewStimStims(tsv_pattern="stims.mat").readmetadata([f])
    assert [q["angle"] for q in p] == [30, 60]
    assert p[0]["contrast"] == 0.5
    assert p[0]["rect"] == [0, 0, 800, 600]
    assert p[0]["dispprefs"] == ["BGpretime", 0.5]
    json.dumps(p)  # ingestion writes the parameters to JSON


def test_a_plaid_holds_its_second_gratings_parameters(tmp_path):
    f = save(tmp_path / "stims.mat", script(grating(30, ps_add=grating(120))))
    (p,) = NewStimStims().readmetadatafromfile(f)
    assert p["angle"] == 30
    assert p["ps_add"]["angle"] == 120
    assert p["ps_add"]["contrast"] == 0.5
    json.dumps(p)


def test_an_object_without_parameters_is_replaced_by_its_fields(tmp_path):
    f = save(tmp_path / "stims.mat", script(grating(30, other=BASE)))
    (p,) = NewStimStims().readmetadatafromfile(f)
    assert p["other"] == {"loaded": 0, "displaystruct": [], "displayprefs": []}


def test_script_subclass(tmp_path):
    s = obj("periodicscript", PSparams={"angle": 0.0}, stimscript=script(grating(45)))
    (p,) = NewStimStims().readmetadatafromfile(save(tmp_path / "stims.mat", s))
    assert p["angle"] == 45


def test_projector_record_is_read_not_the_visual_one(tmp_path):
    visual = save(tmp_path / "stims.mat", script(grating(30)))
    mask = "/Volumes/remote/ChR2Masks/Center_90_OrthoC_10_.bmp"
    params = {"dirname": mask, "BG": 0.0, "intensity": 1.0, "image_OrthoC": -1.0}
    projector = save(
        tmp_path / "stims_alt.mat",
        script(obj("flashimageseqstim", params=params, stimulus=BASE)),
    )
    (p,) = NewStimStims(tsv_pattern="stims_alt.mat").readmetadata([visual, projector])
    assert p["dirname"] == mask
    assert p["imageFile"] == "Center_90_OrthoC_10_.bmp"
    assert p["image_Center"] == 90
    assert p["image_OrthoC"] == -1  # a parameter the stimulus already has is kept


def test_unreadable_projector_record_does_not_fall_back_to_the_visual_one(tmp_path):
    visual = save(tmp_path / "stims.mat", script(grating(30)))
    projector = tmp_path / "stims_alt.mat"
    savemat(str(projector), {"MTI2": cell()})
    with pytest.raises(ValueError, match="saveScript"):
        NewStimStims(tsv_pattern="stims_alt.mat").readmetadata([visual, str(projector)])


def test_a_stimulus_whose_parameters_cannot_be_found_is_an_error(tmp_path):
    f = save(tmp_path / "stims.mat", script(grating(30), BASE))
    with pytest.raises(ValueError, match=r"parameters of a stimulus stimulus.*stims\.mat"):
        NewStimStims().readmetadatafromfile(f)


def test_image_name_parameters():
    q = NewStimStims.imageNameParameters(
        "/Volumes/remote/2017-05-19/ChR2Masks/Center_90_PreferredC_0_OrthoC_10_OriRange_15_.bmp"
    )
    assert q == {
        "imageFile": "Center_90_PreferredC_0_OrthoC_10_OriRange_15_.bmp",
        "image_Center": 90,
        "image_PreferredC": 0,
        "image_OrthoC": 10,
        "image_OriRange": 15,
    }
    # a Windows path, and a name with no NAME_VALUE pairs
    assert NewStimStims.imageNameParameters(r"C:\masks\EllipseMask.bmp") == {
        "imageFile": "EllipseMask.bmp"
    }
