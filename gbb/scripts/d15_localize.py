"""Exploratory D15-I, native anatomy first."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from gbb.laminar.imaging import samegrid, save
from gbb.parcellation import inference, registration, tissue


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write(p, x):
    p.write_text(json.dumps(x, indent=2), encoding="utf8")


def validate(atlas):
    if atlas.get("julich", {}).get("provider") != "Julich-Brain":
        raise ValueError("Jülich-Brain is required")
    for key in ("julich", "regional"):
        if key not in atlas:
            continue
        a = atlas[key]
        if not all(a.get(k) for k in ("provider", "space", "version", "maps", "template")):
            raise ValueError("Missing atlas metadata")
        if any(not re.fullmatch("[A-Za-z0-9_-]+", k) or k == "template_slab" for k in a["maps"]):
            raise ValueError("Unsafe region key")
        if key == "julich" and set(a["maps"]) != set(a.get("regions", {})):
            raise ValueError("Name every Jülich region")


def load_atlas(path):
    atlas = read(path)
    validate(atlas)
    for key in ("julich", "regional"):
        if key not in atlas:
            continue
        a = atlas[key]

        def checked(f):
            p = (path.parent / f).resolve()
            if hashlib.sha256(p.read_bytes()).hexdigest() != a["sha256"][f]:
                raise ValueError(f"Checksum failed: {p}")
            return str(p)

        a["template"] = checked(a["template"])
        a["maps"] = {k: checked(v) for k, v in a["maps"].items()}
    return atlas


def qc(base, out, j, r, roi, h, v, z):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = np.argwhere(roi)
    lo = np.maximum(xyz.min(0) - 15, 0)
    hi = xyz.max(0) + 16
    levels = np.quantile(xyz[:, 2], [0.12, 0.38, 0.62, 0.88]).astype(int)

    def vol(name):
        return nib.load(base / (name + ".nii.gz")).get_fdata(dtype=np.float32)

    panels = [
        ("Native INV2", vol("slab")),
        ("Whole on slab", vol("whole_on_slab")),
        ("Template on slab", vol("julich_template_slab")),
        ("Jülich max", j),
        ("INV1 / (INV2 + 1)", vol("ratio")),
        ("Volume depth proxy", v),
    ]
    if r is not None:
        panels.insert(4, ("Regional max", r))
    if z is not None:
        panels.append(("Localizer Z", z))
    fig, axes = plt.subplots(len(levels), len(panels), figsize=(3 * len(panels), 12))
    for row, k in enumerate(levels):
        idx = np.s_[lo[0] : hi[0], lo[1] : hi[1], k]
        for col, (name, x) in enumerate(panels):
            ax = axes[row, col]
            im = x[idx].T
            if x is v:
                ax.imshow(np.ma.masked_less(im, 0), origin="lower", cmap="turbo", vmin=0, vmax=1)
            elif x is j or x is r:
                ax.imshow(im, origin="lower", cmap="magma", vmin=0, vmax=1)
            elif x is z:
                ax.imshow(im, origin="lower", cmap="coolwarm", vmin=-5, vmax=5)
            else:
                ax.imshow(
                    im,
                    origin="lower",
                    cmap="gray",
                    vmin=0,
                    vmax=0.45 if name.startswith("INV1") else np.percentile(im, 99),
                )
            if x is not v:
                ax.contour(roi[idx].T, [0.5], colors="cyan", linewidths=0.65)
            if not row:
                ax.set_title(name)
            if not col:
                ax.set_ylabel(f"k = {k}")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        "Candidate in cyan   |   Native array slices   |   Blue to red = pial to white matter"
    )
    fig.tight_layout()
    fig.savefig(out / "qc.png", dpi=115)
    plt.close(fig)


def segment(a):
    base = a.prepared.resolve()
    out = a.out.resolve()
    atlas = read(base / "registered.json")
    validate(atlas)
    row = read(base / "input.json")
    ref = nib.load(base / "slab.nii.gz")

    def load(path):
        x = samegrid(str(path), ref)
        if x.shape != ref.shape or not np.isfinite(x).all():
            raise ValueError("Invalid native map")
        return x

    def pool(name):
        x = np.maximum.reduce([load(base / f"{name}_{k}.nii.gz") for k in atlas[name]["maps"]])
        if x.max() <= 0 or x.min() < 0 or x.max() > 1.0001:
            raise ValueError("Invalid registered prior")
        return x

    j = pool("julich")
    r = pool("regional") if "regional" in atlas and not a.julich_only else None
    z = load(a.z) if a.z else None
    seg = load(base / "tissue.nii.gz")
    spacing = ref.header.get_zooms()
    roi, info = inference.select(seg, spacing, j, r, z, a.margin, a.core, a.min_mm3)
    h, v = inference.depth(seg, roi, spacing)
    counts = np.histogram(v[roi], bins=np.linspace(0, 1, 4))[0].tolist()
    info.update(
        subject=row["subject"],
        regional=r is not None,
        core=a.core,
        margin_mm=a.margin,
        min_mm3=a.min_mm3,
        anatomical_counts=counts,
        prepared=str(base),
        z=str(a.z.resolve()) if a.z else None,
        review_required=True,
    )
    out.mkdir(parents=True)
    for name, x in [
        ("roi", roi.astype("uint8")),
        ("harmonic", h),
        ("depth", v),
        ("julich_max", j),
        ("regional_max", r),
    ]:
        if x is not None:
            save(out / (name + ".nii.gz"), x, ref)
    write(out / "report.json", info)
    print(info)
    qc(base, out, j, r, roi, h, v, z)
    if a.manifest:
        doc = read(a.manifest)
        if (
            doc["subject"] != row["subject"]
            or doc["session"] != row["session"]
            or [Path(f).resolve() for f in doc["anatomy"]]
            != [Path(pair[1]).resolve() for pair in row["slab"]]
        ):
            raise ValueError("Manifest and anatomy mismatch")
        if not min(counts):
            raise ValueError("Missing depth band")
        doc.update(
            roi=str(out / "roi.nii.gz"),
            depth=str(out / "depth.nii.gz"),
            tissue=str(base / "tissue.nii.gz"),
            patches=a.patches,
            d15=info,
        )
        write(out / "candidate_manifest.json", doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["inventory", "register", "segment"]:
        q = sub.add_parser(name)
        if name != "segment":
            q.add_argument("--root", required=True, type=Path)
        if name != "inventory":
            q.add_argument("--out", required=True, type=Path)
        if name == "register":
            q.add_argument("--subject", required=True)
            q.add_argument("--atlas", type=Path, required=True)
        if name == "segment":
            q.add_argument("--prepared", type=Path, required=True)
            q.add_argument("--julich-only", action="store_true")
            q.add_argument("--manifest", type=Path)
            q.add_argument("--patches", type=int, choices=[1, 2, 3], default=1)
            q.add_argument("--z", type=Path)
            q.add_argument("--core", type=float, default=0.2)
            q.add_argument("--margin", type=float, default=3.0)
            q.add_argument("--min-mm3", type=float, default=1.0)
    a = p.parse_args()
    if a.command == "segment":
        return segment(a)
    rows = tissue.discover(a.root.resolve())
    if not rows:
        p.error("No ds005238 anatomy found")
    if a.command == "inventory":
        for row in rows:
            print(
                row["subject"],
                row["session"],
                "whole",
                len(row["whole"]),
                "slab",
                len(row["slab"]),
                "eligible",
                row["eligible"],
            )
        return
    matches = [r for r in rows if r["subject"] == a.subject and r["eligible"]]
    if len(matches) != 1:
        p.error(
            "Need exactly one eligible session. Check inventory or point --root at one session."
        )
    # Fixed sampling seed plus serial reductions for repeatability.
    registration.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    atlas = load_atlas(a.atlas)
    a.out.mkdir(parents=True)
    write(a.out / "input.json", matches[0])
    tissue.prepare(matches[0], a.out)
    registration.transfer(a.out, atlas)
    write(a.out / "registered.json", atlas)
    print("Prepared", a.out)


if __name__ == "__main__":
    main()
