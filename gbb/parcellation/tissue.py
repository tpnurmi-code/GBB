from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as nd

from gbb.laminar import imaging as im


def discover(root):
    rows = []
    for folder in sorted(Path(root).rglob("anat")):
        sub = next((x for x in folder.parts if x.startswith("sub-")), None)
        if sub is None:
            continue

        def pairs(tag):
            result = []
            for fn in sorted(folder.glob(f"{sub}_*acq-{tag}_*_inv-2_part-mag_MP2RAGE.nii.gz")):
                first = fn.with_name(fn.name.replace("inv-2", "inv-1"))
                if first.exists():
                    result.append([str(first.resolve()), str(fn.resolve())])
            return result

        wb = pairs("wholebrain")
        slab = pairs("highres")
        rows.append(
            dict(
                subject=sub,
                session=folder.parent.name,
                whole=wb,
                slab=slab,
                eligible=len(wb) == 1 and bool(slab),
            )
        )
    return rows


def paired(files):
    for i, (p1, p2) in enumerate(files):
        a, b = nib.load(p1), nib.load(p2)
        if (
            len(b.shape) != 3
            or a.shape != b.shape
            or not np.allclose(a.affine, b.affine, atol=0.001)
        ):
            raise ValueError("Check inversion grids")
        x, y = [img.get_fdata(dtype=np.float32) for img in (a, b)]
        if not i:
            ref = b
            fixed = im.itk(y, b.affine)
            u, v = x.copy(), y.copy()
        else:
            trans = im.align(fixed, im.itk(y, b.affine), False)
            u += im.warp(im.itk(x, b.affine), fixed, trans)
            v += im.warp(im.itk(y, b.affine), fixed, trans)
    return ref, u / len(files), v / len(files)


def prepare(row, out):
    if not row["eligible"]:
        raise ValueError(
            "Path A requires one matched whole-brain pair and at least one matched highres pair"
        )
    for key in ["whole", "slab"]:
        ref, u, v = paired(row[key])
        if key == "whole" and min(np.array(ref.shape) * ref.header.get_zooms()) < 120:
            raise ValueError("Truncated whole brain field")
        im.save(out / (key + ".nii.gz"), v, ref)
        if key == "slab":
            q = u / (v + 1)
            csf = (q > 0.34) | (v < 300)
            lab, _ = nd.label(
                (nd.gaussian_filter(np.minimum(q, 0.7), 0.55) > 0.145) & ~nd.binary_dilation(csf)
            )
            wm = (np.bincount(lab.ravel())[lab] > 1000) & (lab > 0)
            seg = np.where(v < 300, 0, np.where(csf, 1, np.where(wm, 3, 2))).astype("uint8")
            im.save(out / "tissue.nii.gz", seg, ref)
            im.save(out / "ratio.nii.gz", q, ref)
        del u, v
