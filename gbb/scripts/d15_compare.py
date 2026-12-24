"""Measure repeatability or atlas sensitivity on the identical anatomical grid."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from gbb.laminar.imaging import samegrid


def compare(left, right):
    reports = [json.loads((f / "report.json").read_text(encoding="utf8")) for f in (left, right)]
    if reports[0]["subject"] != reports[1]["subject"]:
        raise ValueError("Different participants")
    ref = nib.load(left / "roi.nii.gz")
    a = ref.get_fdata() > 0
    b = samegrid(right / "roi.nii.gz", ref) > 0
    common = a & b

    def dice(x, y):
        n = int(x.sum() + y.sum())
        return float(2 * (x & y).sum() / n) if n else None

    d1, d2 = [samegrid(f / "depth.nii.gz", ref) for f in (left, right)]
    bands = [np.minimum(np.floor(d * 3), 2) for d in (d1, d2)]
    return dict(
        subject=reports[0]["subject"],
        dice=dice(a, b),
        band_dice=[dice(a & (bands[0] == k), b & (bands[1] == k)) for k in range(3)],
        depth_mae_in_overlap=float(np.mean(abs(d1[common] - d2[common]))) if common.any() else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.left, a.right), indent=2))
