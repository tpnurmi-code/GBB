# ruff: noqa: E402
import json

import nibabel as nib
import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("sklearn")
from gbb.data.laminar_windows import LaminarWindows
from gbb.laminar.imaging import align, anatomy, itk, loadrun, plans, warp
from gbb.laminar.matching import match
from gbb.laminar.pipeline import group, process
from gbb.laminar.spatial import harmonic
from gbb.laminar.timing import ORDER, clock, design, nominal, read_events


def test_clocks():
    assert sum(map(len, ORDER.values())) == 24
    for sub, orders in ORDER.items():
        for j in range(len(orders)):
            _, counts = np.unique([x[2] for x in nominal(sub, j + 1)], return_counts=True)
            assert np.all(counts == (2 if sub == "12" else 4))
    assert nominal("sub-07", 1)[0][0] == 0
    assert nominal("sub-07", 2)[0][0] == 30
    t = clock(dict(time={"samples": {"AcquisitionTime": ["235958.7", "000001.0", "000002.5"]}}), 3)
    np.testing.assert_allclose(t, [0, 2.3, 3.8])
    with pytest.raises(ValueError):
        clock({"RepetitionTime": 2.2697}, 401)
    for n in [400, 401]:
        for layout in ["bold_first", "nulled_first"]:
            times, u, b, w = plans({"layout": layout, "raw_tr": 2.0, "discard": 3}, n)
            assert b.max() + 2 < n and np.all(w == 0.5)
            assert u[0] % 2 == int(layout == "bold_first")


def test_events(tmp_path):
    p = tmp_path / "events.tsv"
    p.write_text("onset\tduration\ttrial_type\n1000\t2000\tD2\n")
    assert read_events(dict(format="table", path=p, unit="ms")) == [(1, 2, "D2", 1)]
    p.write_text("0 4 1\n")
    assert read_events(dict(format="fsl", files={"a": p})) == [(0, 4, "a", 1)]
    p.write_text("0\n1\n1\n0\n")
    j = tmp_path / "stim.json"
    j.write_text(json.dumps(dict(Columns=["d"], StartTime=-0.5, SamplingFrequency=2)))
    assert read_events({"format": "sampled", "path": p, "json": j}) == [(0, 1, "d", 1)]


def test_depth():
    s = np.full((7, 8, 8), 2)
    s[:, :, 0] = 1
    s[:, :, -1] = 3
    d = harmonic(s, s == 2, [1.0, 1.0, 0.5])
    np.testing.assert_allclose(d.reshape(7, 8, 6)[3, 4], (np.arange(6) + 0.5) / 6)


def test_matching():
    a = dict(
        subject="a",
        patches=3,
        conditions=["x", "y", "z"],
        space="native-RAS-centered",
        area="S1",
        hemisphere="right",
        xyz=np.repeat(np.eye(3) * 10, 3, axis=0),
        beta=np.repeat(np.eye(3), 3, axis=0),
    )
    p = [6, 7, 8, 0, 1, 2, 3, 4, 5]
    b = dict(a, subject="b", xyz=a["xyz"][p] + 3, beta=a["beta"][p])
    _, rows = match([a, b])
    assert [r[2] - 1 for r in rows[9:]] == p


def test_rigid_and_anatomy(tmp_path):
    grid = np.indices((32, 36, 26))
    x = np.exp(-np.sum((grid - np.array([13, 15, 12])[:, None, None, None]) ** 2, axis=0) / 55)
    im = itk(x, np.eye(4))
    tr = align(im, im, False)
    np.testing.assert_allclose(warp(im, im, tr), x, atol=0.02)
    f = tmp_path / "inv.nii.gz"
    nib.save(nib.Nifti1Image(x, np.eye(4)), f)
    _, _, s = anatomy(dict(anatomy=[f]), tmp_path)
    assert np.unique(s).size == 4


def test_phantom(tmp_path):
    shape = (27, 18, 8)

    def write(name, x):
        p = tmp_path / (name + ".nii.gz")
        nib.save(nib.Nifti1Image(x.astype("f4"), np.eye(4)), p)
        return str(p)

    seg = np.full(shape, 2)
    seg[:, :, 0] = 1
    seg[:, :, -1] = 3
    events = dict(format="blocks", start=10, period=18, duration=8, order=["a", "b", "c"] * 4)
    t = np.arange(0, 240, 1.0)
    _, h, _ = design(read_events(events), t[1::2])
    arr = np.ones((*shape, len(t)), np.float32) * 1000
    arr[..., 1::2] = 500 - 10 * h[:, np.arange(shape[0]) // 9].T[:, None, None, :]
    rec = dict(layout="bold_first", events=events, image=write("run1", arr), raw_tr=1.0)
    _, r = loadrun(rec, motion=False)
    assert r["values"][0, 0, 0, 7] > 0
    tf = tmp_path / "id.tfm"
    sitk.WriteTransform(sitk.Euler3DTransform(), str(tf))
    doc = dict(
        subject="sub-A",
        runs=[rec, dict(rec, image=write("run2", arr))],
        anatomy=[write("a", seg)],
        tissue=write("seg", seg),
        roi=write("roi", seg == 2),
        epi_to_anat=str(tf),
        patches=3,
        conditions=["a", "b", "c"],
        hemisphere="right",
        space="native-RAS-centered",
        radius_mm=15,
    )
    p = tmp_path / "manifest.json"
    for s in ["A", "B"]:
        doc["subject"] = "sub-" + s
        p.write_text(json.dumps(doc))
        process(p, tmp_path / s, motion=False)
    b = tmp_path / "A"
    group([b, tmp_path / "B"], tmp_path / "group", 0.6, None)
    assert (tmp_path / "group/correspondence.tsv").exists()
    assert len(np.unique(nib.load(b / "group_roi_mask.nii").get_fdata())) == 10
    with pytest.raises(ValueError):
        LaminarWindows(b, [1], 5, 2)
    ds = LaminarWindows(b, [2], 5, 2)
    assert ds.data[0][0].shape == (119, 9)
    assert len(ds) == 113
    assert json.loads((b / "result.json").read_text())["runs"][1]["heldout_profile_cosine"] > 0.99


def test_soft():
    from gbb.laminar.matching import soft_rows

    base = dict(conditions=["a", "b"], space="native-RAS-centered", hemisphere="right", area="S1")
    r = dict(base, subject="ref", xyz=np.ones((6, 3)), beta=[[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)
    x = dict(base, subject="s", xyz=np.ones((3, 3)), beta=[[0.0, 1.0]] * 3)
    rows = list(soft_rows([r, x], r, 0.6))
    for i in range(1, 4):
        items = [z for z in rows if z[0] == "s" and z[1] == i]
        assert sum(z[4] for z in items) == pytest.approx(1)
        assert items[1][4] > 0.5 and all(z[1] % 3 == z[2] % 3 for z in items)


def test_bold_glm():
    from gbb.laminar.imaging import glm

    t = np.arange(100)
    x = np.sin(t * 0.3)
    rec = dict(
        times=t,
        names=["a"],
        hrf=x[:, None],
        motion=np.zeros((100, 6)),
        keep=t >= 0,
        values=(-x)[None, None, None, :],
        bold=x[None, None, None, :],
    )
    assert np.isclose(glm(rec, ["a"], "bold").item(), 1.0)
    assert np.isclose(glm(rec, ["a"]).item(), -1.0)


def test_spm(tmp_path):
    from scipy.io import savemat

    file = tmp_path / "events.mat"
    on = np.empty((1, 2), dtype=object)
    on[0, 0] = [1.0, 3.0]
    on[0, 1] = [6.0]
    savemat(
        file,
        dict(
            names=np.array([["a", "b"]], object),
            onsets=on,
            durations=np.array([[1.0, 2.0]], object),
        ),
    )
    assert read_events(dict(format="spm", path=file)) == [
        (1, 1, "a", 1),
        (3, 1, "a", 1),
        (6, 2, "b", 1),
    ]
