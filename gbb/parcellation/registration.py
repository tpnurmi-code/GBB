"""ITK physical LPS pull transforms. No changes to the functional or anatomical grid."""

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from gbb.laminar import imaging as im


def image(path):
    a = nib.load(path)
    x = a.get_fdata(dtype=np.float32).squeeze()
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite 3D volume {path}")
    return im.itk(x, a.affine)


def register(fixed, moving, initial):
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.045, 42)
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.4])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=0.02, numberOfIterations=120
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial, inPlace=True)
    reg.Execute(fixed, moving)
    if reg.GetMetricNumberOfValidPoints() < 500 or not np.isfinite(reg.GetMetricValue()):
        raise ValueError("Check registration overlap")
    return initial


def affine(fixed, moving):
    fixed = sitk.Shrink(fixed, [2] * 3)
    rigid = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    rigid = register(fixed, moving, rigid)
    tr = sitk.AffineTransform(3)
    tr.SetCenter(rigid.GetCenter())
    tr.SetMatrix(rigid.GetMatrix())
    tr.SetTranslation(rigid.GetTranslation())
    tr = register(fixed, moving, tr)
    m = np.array(tr.GetMatrix()).reshape(3, 3)
    if np.linalg.det(m) <= 0 or np.max(abs(np.linalg.svd(m, compute_uv=False) - 1)) > 0.25:
        raise ValueError("Unsafe affine scaling or reflection")
    return tr


def transfer(base, atlas):
    if atlas.get("julich", {}).get("provider") != "Julich-Brain" or not atlas["julich"].get("maps"):
        raise ValueError("Jülich-Brain maps required")
    slab = image(base / "slab.nii.gz")
    whole = image(base / "whole.nii.gz")
    tx = im.align(slab, whole)
    sitk.WriteTransform(tx, str(base / "slab_to_whole.tfm"))
    sitk.WriteImage(sitk.Resample(whole, slab, tx), str(base / "whole_on_slab.nii.gz"))
    for name in ["julich", "regional"]:
        if name not in atlas:
            continue
        template = image(atlas[name]["template"])
        tr = affine(whole, template)
        sitk.WriteTransform(tr, str(base / (name + "_whole_to_template.tfm")))
        full = sitk.CompositeTransform([tr, tx])
        sitk.WriteImage(
            sitk.Resample(template, slab, full), str(base / (name + "_template_slab.nii.gz"))
        )
        for key, path in atlas[name]["maps"].items():
            src = image(path)
            v = sitk.GetArrayViewFromImage(src)
            if v.min() < -0.0001 or v.max() > 1.0001 or v.max() <= 0:
                raise ValueError("Probability map out of range")
            result = sitk.Resample(src, slab, full)
            sitk.WriteImage(result, str(base / f"{name}_{key}.nii.gz"))
