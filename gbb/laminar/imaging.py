"""One resampling per volume. RAS NIfTI / SimpleITK physical LPS conventions."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .timing import clock, design, read_events

LPS = np.diag([-1.0, -1.0, 1.0])


def save(path, data, ref, tr=None):
    im = nib.Nifti1Image(data, ref.affine)
    im.header.set_xyzt_units("mm", "sec")
    if tr is not None:
        im.header.set_zooms((*im.header.get_zooms()[:3], tr))
    nib.save(im, path)


def itk(x, aff):
    im = sitk.GetImageFromArray(np.asarray(x, np.float32).T.copy())
    r = LPS @ aff[:3, :3]
    sp = np.linalg.norm(r, axis=0)
    d = r / sp
    if not np.allclose(d.T @ d, np.eye(3), atol=0.001):
        raise ValueError("Sheared affine; rectify input first")
    im.SetSpacing(sp.tolist())
    im.SetDirection(d.ravel().tolist())
    im.SetOrigin((LPS @ aff[:3, 3]).tolist())
    return im


def align(fixed, moving, mi=True):
    """Same-session initial alignment from scanner physical coordinates."""
    tr = sitk.Euler3DTransform()
    tr.SetCenter(
        fixed.TransformContinuousIndexToPhysicalPoint(
            ((np.array(fixed.GetSize()) - 1) / 2).tolist()
        )
    )
    reg = sitk.ImageRegistrationMethod()
    if mi:
        reg.SetMetricAsMattesMutualInformation(48)
    else:
        reg.SetMetricAsCorrelation()
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.045, 42)
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([0.8, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=0.5, minStep=0.01, numberOfIterations=45
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(tr, inPlace=True)
    reg.Execute(fixed, moving)
    if not np.isfinite(reg.GetMetricValue()) or reg.GetMetricNumberOfValidPoints() < 100:
        raise ValueError("Insufficient registration overlap")
    return tr


def warp(x, fixed, tr):
    return sitk.GetArrayFromImage(
        sitk.Resample(x, fixed, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ).T


def plans(rec, n):
    meta = json.loads(Path(rec["sidecar"]).read_text()) if rec.get("sidecar") else {}
    raw = rec.get("times_s")
    if raw is None and "raw_tr" in rec:
        raw = np.arange(n) * rec["raw_tr"]
    t = clock(meta, n, raw)
    skip = int(rec.get("discard", 0))
    if skip < 0:
        raise ValueError("Negative discard")
    layout = rec["layout"]
    if layout == "corrected":
        ix = np.arange(skip, n)
        return t[ix], ix, ix, np.zeros(len(ix))
    if layout not in ("bold_first", "nulled_first"):
        raise ValueError("Set explicit layout")
    j = int(layout == "nulled_first")
    b = np.arange(j, n, 2)[skip:]
    u = np.arange(1 - j, n, 2)[skip:]
    if len(b) < 2:
        raise ValueError("No BOLD pairs")
    u = u[(t[u] > t[b[0]]) & (t[u] < t[b[-1]])]
    idx = np.searchsorted(t[b], t[u]) - 1
    lo = b[idx]
    return t[u], u, lo, (t[u] - t[lo]) / (t[lo + 2] - t[lo])


def loadrun(rec, ref=None, motion=True):
    im = nib.load(rec["image"])
    if len(im.shape) != 4:
        raise ValueError("Need 4D input")
    times, u, b, w = plans(rec, im.shape[-1])
    if len(times) < 16:
        raise ValueError("Too few data points")
    ev = read_events(rec["events"])
    names, h, raw = design(ev, times)
    data = im.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite input")
    corr = rec["layout"] == "corrected"
    if ref is None:
        ref = itk(data[..., b[:3]].mean(-1), im.affine)
    shape = tuple(ref.GetSize())
    y = np.zeros((*shape, len(u)), np.float32)
    bold = np.zeros_like(y)
    params = []
    last = None

    def realign(k):
        x = itk(data[..., k], im.affine)
        transform = align(ref, x, False) if motion else sitk.Euler3DTransform()
        return warp(x, ref, transform), transform

    for i, (left, r, alpha) in enumerate(zip(b, u, w)):
        if corr:
            y[..., i], tr = realign(left)
        else:
            if last is None or b[i - 1] + 2 != left:
                last = realign(left)
            prev, tr = last
            last = realign(left + 2)
            bold[..., i] = (1 - alpha) * prev + alpha * last[0]
            # Interpolate motion at the nulled timestamp using small rigid displacements.
            blend = sitk.Euler3DTransform(tr)
            blend.SetParameters(
                tuple(
                    (1 - alpha) * np.array(tr.GetParameters())
                    + alpha * np.array(last[1].GetParameters())
                )
            )
            tr = blend
            y[..., i] = warp(itk(data[..., r], im.affine), ref, tr)
        params.append(tr.GetParameters())
        if i % 25 == 0:
            print("Motion", i + 1, "/", len(u), flush=True)
    params = np.asarray(params)
    fd = np.abs(np.diff(params, axis=0, prepend=params[:1])) @ np.array([50, 50, 50, 1, 1, 1])
    keep = fd <= float(rec.get("max_fd_mm", 0.5))
    if keep.mean() < 0.75:
        raise ValueError("More than 25% high-motion frames")
    if corr:
        if rec.get("sign") not in (-1, 1):
            raise ValueError("corrected requires sign +1 or -1")
        proxy = np.mean(y, axis=-1)
        valid = np.all(np.isfinite(y), axis=-1)
        y *= rec["sign"]
    else:
        mean = bold.mean(-1)
        valid = (bold.min(-1) > 0.05 * np.percentile(mean, 99)) & (y.min(-1) > 0)
        proxy = (mean + y.mean(-1)) / np.maximum(np.abs(mean - y.mean(-1)), 0.03 * mean.max())
        proxy[~valid] = 0
        np.divide(y, bold, out=y, where=valid[..., None])
        baseline = y.mean(-1)
        valid &= baseline > 1e-6
        np.divide(y, baseline[..., None], out=y, where=valid[..., None])
        y -= 1
        y *= -100
    y[~valid] = 0
    if not corr:
        np.divide(bold, mean[..., None], out=bold, where=valid[..., None])
        bold -= 1
        bold *= 100
        bold[~valid] = 0
    return ref, dict(
        bold=None if corr else bold,
        values=y,
        valid=valid,
        proxy=proxy,
        times=times,
        fd=fd,
        keep=keep,
        motion=params,
        names=names,
        hrf=h,
        stimulus=raw,
        events=ev,
    )


def anatomy(doc, out):
    paths = doc["anatomy"]
    first = nib.load(paths[0])
    mean = first.get_fdata(dtype=np.float32)
    fixed = itk(mean, first.affine)
    for path in paths[1:]:
        img = nib.load(path)
        moving = itk(img.get_fdata(dtype=np.float32), img.affine)
        mean += warp(moving, fixed, align(fixed, moving, False))
    mean /= len(paths)
    save(out / "anatomy.nii.gz", mean, first)
    if doc.get("tissue"):
        seg = samegrid(doc["tissue"], first)
        if not np.isin(seg, [0, 1, 2, 3]).all():
            raise ValueError("Tissue must be 0 background, 1 CSF, 2 GM, 3 WM")
        seg = seg.astype(np.uint8)
    else:
        # Exploratory, assumes positive T1-like INV2 contrast. Never reconstruct signed UNI from magnitudes.
        x = itk(mean, first.affine)
        mask = sitk.OtsuThreshold(x, 0, 1, 128)
        n4 = sitk.N4BiasFieldCorrectionImageFilter()
        n4.SetMaximumNumberOfIterations([25, 15, 10])
        n4.Execute(sitk.Shrink(x, [2, 2, 2]), sitk.Shrink(mask, [2, 2, 2]))
        corrected = x / sitk.Exp(n4.GetLogBiasFieldAsImage(x))
        cl = sitk.OtsuMultipleThresholds(corrected, 3)
        seg = sitk.GetArrayFromImage(cl).T.copy()
        save(out / "bias_corrected.nii.gz", sitk.GetArrayFromImage(corrected).T, first)
    save(out / "tissue.nii.gz", seg, first)
    return first, mean, seg


def samegrid(path, im):
    x = nib.load(path)
    if x.shape != im.shape[:3] or not np.allclose(x.affine, im.affine, atol=0.001):
        raise ValueError(f"{path} must match first anatomy grid")
    return x.get_fdata()


def co_register(anat, mean, epi, proxy, out, doc):
    if doc.get("epi_to_anat"):
        tx = sitk.ReadTransform(doc["epi_to_anat"])
    else:
        tx = align(itk(proxy, epi.affine), itk(mean, anat.affine))
    sitk.WriteTransform(tx, str(out / "epi_to_anat.tfm"))
    warped = warp(itk(mean, anat.affine), itk(proxy, epi.affine), tx)
    save(out / "anatomy_in_epi.nii.gz", warped, epi)
    save(out / "epi_reference.nii.gz", proxy, epi)
    # Continuous anatomy indices -> continuous EPI indices.
    inv = tx.GetInverse()
    origin = np.array(inv.TransformPoint((0.0, 0.0, 0.0)))
    mat = np.eye(4)
    mat[:3, 3] = origin
    mat[:3, :3] = np.column_stack(
        [np.array(inv.TransformPoint(v.tolist())) - origin for v in np.eye(3)]
    )
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return np.linalg.inv(epi.affine) @ flip @ mat @ flip @ anat.affine


def glm(r, cols, contrast="values"):
    ids = [r["names"].index(k) for k in cols]
    t = np.linspace(-1, 1, len(r["times"]))
    motion = r["motion"]
    x = np.column_stack([r["hrf"], np.ones(len(t)), t, t * t, motion])
    mask = r["keep"]
    rank = np.linalg.matrix_rank(x[mask])
    if (
        rank - np.linalg.matrix_rank(x[mask, len(r["names"]) :]) != len(r["names"])
        or mask.sum() - rank < 5
    ):
        raise ValueError("Unidentifiable design after censoring")
    # Fit only the localization run. D1/D5 are explicitly modeled when present.
    matrix = np.linalg.pinv(x[mask])[ids]
    return r[contrast][..., mask] @ matrix.T.astype(np.float32)
