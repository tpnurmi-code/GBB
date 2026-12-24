import numpy as np
import pytest

from gbb.laminar.spatial import graph
from gbb.parcellation.inference import cut, depth, select
from gbb.scripts.d15_localize import validate


def scene():
    seg = np.full((17, 12, 8), 2, np.uint8)
    seg[10, :, :] = 1
    j = np.zeros(seg.shape)
    j[2:7] = 0.8
    return seg, j, np.zeros_like(j)


def test_require_julich():
    with pytest.raises(ValueError, match="required"):
        validate({"regional": {}})


def test_border():
    seg, j, z = scene()
    z[8:10, 2:6, 2:6] = 5
    z[11:13] = 9
    roi, info = select(seg, [1] * 3, j, z=z)
    assert info["mode"] == "border_review" and roi[8].any() and not roi[11:].any()
    assert info["max_distance_mm"] == 3


def test_gap():
    seg, j, z = scene()
    j[9] = 0.9
    z[11:13] = 8
    with pytest.raises(ValueError, match="Abstain"):
        select(seg, [1] * 3, j, z=z)


def test_prefer():
    seg, j, z = scene()
    z[3:5, 2:6, 2:6] = 4
    z[8:10] = 7
    roi, info = select(seg, [1] * 3, j, z=z)
    assert info["mode"] == "in_core" and roi[3].any() and not roi[8].any()


def test_no_evidence():
    seg, j, z = scene()
    with pytest.raises(ValueError, match="Abstain"):
        select(seg, [1] * 3, j, z=z)


def test_strict_radius():
    seg, j, z = scene()
    z[8:10] = 9
    with pytest.raises(ValueError):
        select(seg, [1] * 3, j, np.ones_like(j), z, margin=0)


def test_planar():
    seg = np.full((9, 9, 8), 2, np.uint8)
    seg[:, :, 0] = 1
    seg[:, :, -1] = 3
    h, v = depth(seg, seg == 2, [0.5] * 3)
    for x in (h, v):
        assert np.allclose(x[4, 4, 1:7], (np.arange(6) + 0.5) / 6, atol=0.015)


def test_no_wm():
    seg, j, z = scene()
    with pytest.raises(ValueError, match="boundary"):
        depth(seg, j > 0, [1] * 3)


def test_optimum():
    from itertools import product

    g = graph(np.ones((5, 1, 1), bool), [1] * 3)
    score = np.array([0.5, -0.1, 0.3, -1, 0.1])

    def cost(x):
        return 0.22 * np.abs(np.diff(np.array(x, dtype=int))).sum() - np.dot(score, x)

    assert cost(cut(g, score)) == pytest.approx(min(map(cost, product([0, 1], repeat=5))))


def test_checksums(tmp_path):
    import json

    from gbb.scripts.d15_localize import load_atlas

    (tmp_path / "t").write_bytes(b"changed")
    spec = dict(
        julich=dict(
            provider="Julich-Brain",
            space="ICBM",
            version="3.1",
            template="t",
            maps={"a": "t"},
            regions={"a": "S1"},
            sha256={"t": "wrong"},
        )
    )
    (tmp_path / "a.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Checksum"):
        load_atlas(tmp_path / "a.json")


def test_incomplete_slab(tmp_path):
    from gbb.parcellation.tissue import discover

    folder = tmp_path / "sub-15" / "ses-01" / "anat"
    folder.mkdir(parents=True)
    for i in (1, 2):
        (folder / f"sub-15_ses-01_acq-highres_run-001_inv-{i}_part-mag_MP2RAGE.nii.gz").touch()
    assert not discover(tmp_path)[0]["eligible"]


def test_compare(tmp_path):
    import nibabel as nib

    from gbb.scripts.d15_compare import compare

    (tmp_path / "report.json").write_text('{"subject":"s"}')
    for f in ("roi", "depth"):
        nib.save(nib.Nifti1Image(np.ones((5, 5, 5)), np.eye(4)), tmp_path / (f + ".nii.gz"))
    assert compare(tmp_path, tmp_path)["dice"] == 1
