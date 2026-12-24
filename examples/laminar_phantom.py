"""Small automated smoke test. Run with python -m examples.laminar_phantom."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from gbb.laminar.pipeline import process
from gbb.laminar.timing import design, read_events

with TemporaryDirectory() as t:
    p = Path(t)
    i, j, z = np.indices((48, 48, 20))
    m = (i - 24) ** 2 + (j - 24) ** 2 < 21**2
    a = z - 0.9 * np.sin(i / 8)
    x = np.select([a < 5, a < 12], [200.0, 500.0], default=800.0) * m
    x += np.random.default_rng(42).normal(0, 5, x.shape) * m

    def save(name, data):
        fn = p / (name + ".nii.gz")
        nib.save(nib.Nifti1Image(data.astype("f4"), np.eye(4)), fn)
        return str(fn)

    events = dict(format="blocks", start=8, period=12, duration=6, order=["a", "b", "c"] * 3)
    tt = np.arange(121)
    _, h, _ = design(read_events(events), tt)
    bold = 700 * m + 80 * np.cos(i / 3) * m + x * 0.2
    stim = (
        h[:, np.minimum(i // 16, 2)].transpose(1, 2, 3, 0)
        * np.exp(-((i - 24) ** 2 + (j - 24) ** 2) / 150)[..., None]
    )
    data = bold[..., None] * (1 + 0.02 * stim)
    data[..., 1::2] *= (0.25 + 0.00045 * x[..., None]) * (1 - 0.025 * stim[..., 1::2])
    rec = dict(layout="bold_first", events=events, image=save("run1", data), raw_tr=1.0)
    doc = dict(
        subject="sub-A",
        runs=[rec],
        anatomy=[save("a", x)],
        patches=3,
        conditions=["a", "b", "c"],
        hemisphere="right",
        space="native-RAS-centered",
        radius_mm=13,
        localizer_contrast="bold",
    )
    fn = p / "manifest.json"
    fn.write_text(json.dumps(doc))
    process(fn, p / "demo", motion=True)
