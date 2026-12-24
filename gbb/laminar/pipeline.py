"""Exploratory S1 pipeline. Archives remain immutable. Output paths are per fold."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

from . import imaging as im
from .discovery import dump
from .matching import match
from .spatial import partition, summaries
from .timing import write_events

DEPTH = ["superficial", "middle", "deep"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def tsv(p, fields, rows):
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(fields)
        w.writerows(rows)


def montage(folder, background, overlay, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz = np.where((overlay > 0).any((0, 1)))[0]
    if not len(nz):
        return
    fig, ax = plt.subplots(3, 4, figsize=(14, 10))
    for a, z in zip(ax.ravel(), np.linspace(nz[0], nz[-1], 12).astype(int)):
        a.imshow(background[:, :, z].T, cmap="gray", origin="lower")
        mask = overlay[:, :, z].T
        a.imshow(
            np.ma.masked_less_equal(mask, 0),
            alpha=0.5,
            cmap="turbo",
            origin="lower",
            vmin=0,
            vmax=max(1, overlay.max()),
            interpolation="nearest",
        )
        a.set_title(f"Slice {z}")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=120)
    plt.close(fig)


def process(path, out, loc=1, nominal=False, weight=0.6, motion=True, min_vox=5):
    import scipy
    import SimpleITK
    import sklearn

    doc = read(path)
    runs = doc["runs"]
    if not 1 <= loc <= len(runs):
        raise ValueError("Check localizer index")
    if len(set(str(Path(r["image"]).resolve()) for r in runs)) != len(runs):
        raise ValueError("Repeated run paths")
    if len(set(doc["conditions"])) < 2 or len(set(doc["conditions"])) != len(doc["conditions"]):
        raise ValueError("Need at least two conditions")
    if not nominal and any(r["events"]["format"] == "nominal" for r in runs):
        raise ValueError(
            "No measured events. Supply events or explicitly use --allow-nominal for exploration."
        )
    if len({r["layout"] == "corrected" for r in runs}) != 1:
        raise ValueError("Do not pool different contrasts")
    if out.exists():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    out.mkdir(parents=True)
    shutil.copyfile(path, out / "manifest.json")
    for r0 in runs:
        if r0["events"]["format"] == "nominal":
            ev = r0["events"]
            if ev["subject"] != doc["subject"] or not Path(r0["image"]).name.startswith(
                f"{ev['subject']}_{doc['session']}_task-stim_run-{ev['run']:03d}_cbv."
            ):
                raise ValueError("Run/event mismatch")
    k = int(doc["patches"])
    if k < 1 or min_vox < 1:
        raise ValueError("Invalid count")
    nr = loc - 1
    epi = nib.load(runs[nr]["image"])
    print("Localizer", loc, flush=True)
    fixed, r = im.loadrun(runs[nr], motion=motion)
    contrast = doc.get("localizer_contrast", "cbv")
    if contrast not in ("bold", "cbv") or (contrast == "bold" and r["bold"] is None):
        raise ValueError("Invalid localizer contrast")
    key = "bold" if contrast == "bold" else "values"
    beta = im.glm(r, doc["conditions"], key)
    im.save(out / "localizer_beta.nii.gz", beta, epi)
    anat, mean, seg = im.anatomy(doc, out)
    trans = im.co_register(anat, mean, epi, r["proxy"], out, doc)
    atlas = im.samegrid(doc["roi"], anat) if doc.get("roi") else None
    depth = im.samegrid(doc["depth"], anat) if doc.get("depth") else None
    hi, d, native, q, count = partition(
        seg,
        anat.affine,
        trans,
        beta,
        r["valid"],
        k,
        doc["radius_mm"],
        atlas,
        depth,
        weight,
        min_vox,
    )
    im.save(out / "parents.nii.gz", hi, anat)
    im.save(out / "depth.nii.gz", d, anat)
    im.save(out / "group_roi_mask.nii", native, epi)
    im.save(out / "columnar_mask.nii.gz", ((native + 2) // 3).astype(np.int16), epi)
    im.save(out / "depth_purity.nii.gz", q, epi)
    montage(out, mean, np.where(hi > 0, d + 0.01, 0), "depth_qc")
    montage(out, r["proxy"], native, "node_qc")
    montage(out, nib.load(out / "anatomy_in_epi.nii.gz").get_fdata(), native, "alignment_qc")
    print("Native EPI voxel counts", count, flush=True)
    if count.min() < min_vox:
        raise ValueError(
            "Insufficient depth support. Inspect QC and revise geometry or reduce patches."
        )
    xyz, profiles = summaries(native, beta, epi.affine, k)
    if doc.get("common_affine") is not None:
        if doc["space"] == "native-RAS-centered":
            raise ValueError("Name the common space")
        mat = np.array(doc["common_affine"])
        if mat.shape != (4, 4) or abs(np.linalg.det(mat)) < 1e-8:
            raise ValueError("Invalid common affine")
        common = apply_affine(mat, xyz)
    else:
        if doc["space"] != "native-RAS-centered":
            raise ValueError("Supply common affine")
        common = xyz
    info = {
        i + 1: dict(
            label=f"{doc.get('area', 'S1')}_P{i // 3 + 1:02d}_{DEPTH[i % 3]}",
            parent=i // 3 + 1,
            depth=DEPTH[i % 3],
            voxels=int(count[i]),
            centroid_native_ras=xyz[i].tolist(),
        )
        for i in range(3 * k)
    }
    dump(out / "mask_metadata.json", info)
    records = []
    flags = []
    if not doc.get("roi"):
        flags.append("Task peak candidate, S1 identity unverified")
    if not doc.get("tissue"):
        flags.append("Unreviewed INV2 segmentation")
    if not motion:
        flags.append("Motion correction disabled")
    if len(runs) == 1:
        flags.append("No independent run")
    if any(x["events"]["format"] == "nominal" for x in runs):
        flags.append("Nominal design, trigger alignment unverified")
    if not doc.get("common_affine"):
        flags.append("Only centered native RAS as weak spatial cue")
    for i in [nr] + [j for j in range(len(runs)) if j != nr]:
        if i != nr:
            print("Held-out run", i + 1, flush=True)
            _, r = im.loadrun(runs[i], fixed, motion)
        folder = out / doc["subject"] / "NifTi"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"rfunctional_run{i + 1}"
        t = r["times"]
        tr = float(np.mean(np.diff(t)))
        if np.max(abs(np.diff(t) - tr)) > 0.01:
            flags.append(f"Irregular clock run {i + 1}; use exact time vector")
        use = native > 0
        if not np.all(r["valid"][use]):
            raise ValueError("Sample dropout at an assigned voxel. Check common FOV.")
        data = r["values"]
        nodes = np.stack([data[native == j].mean(0) for j in range(1, 3 * k + 1)], axis=1)
        if not np.isfinite(nodes).all() or np.any(nodes.std(0) < 1e-7):
            raise ValueError("Invalid node time series")
        held = im.glm(r, doc["conditions"], key)
        _, bf = summaries(native, held, epi.affine, k)
        cbv_beta = (
            bf
            if key == "values"
            else summaries(native, im.glm(r, doc["conditions"]), epi.affine, k)[1]
        )
        choices = np.asarray(doc["conditions"])
        tsv(
            folder / (stem + "_cbv_betas.tsv"),
            ["id", *choices],
            [[j + 1, *x] for j, x in enumerate(cbv_beta)],
        )
        tsv(
            folder / (stem + "_betas.tsv"),
            ["id", "preferred", *choices],
            [[j + 1, choices[x.argmax()], *x] for j, x in enumerate(bf)],
        )
        a = profiles - profiles.mean(1, keepdims=True)
        b = bf - bf.mean(1, keepdims=True)
        sim = (a * b).sum(1) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-10
        )
        channels = [r["names"].index(c) for c in doc["conditions"]]
        im.save(folder / (stem + ".nii.gz"), data, epi, tr)
        write_events(folder / (stem + "_events.tsv"), r["events"], t[0])
        tsv(
            folder / (stem + "_motion.tsv"),
            ["raw_time_s", "fd_mm", "keep", "rx", "ry", "rz", "tx", "ty", "tz"],
            zip(t, r["fd"], r["keep"].astype(int), *r["motion"].T),
        )
        np.savez_compressed(
            folder / (stem + ".npz"),
            fmri=nodes,
            times_s=t,
            keep=r["keep"],
            stimulus=r["stimulus"][:, channels].astype("f4"),
            conditions=choices,
            all_stimulus=r["stimulus"].astype("f4"),
            all_conditions=r["names"],
            localizer=i == nr,
        )
        records.append(
            dict(
                run=i + 1,
                role="localizer" if i == nr else "available",
                tr=tr,
                n=len(t),
                mean_fd=float(r["fd"].mean()),
                censored=int((~r["keep"]).sum()),
                heldout_profile_cosine=None if i == nr else float(sim.mean()),
                heldout_preference_agreement=None
                if i == nr
                else float(np.mean(bf.argmax(1) == profiles.argmax(1))),
                source=runs[i]["image"],
                npz=str((folder / (stem + ".npz")).relative_to(out).as_posix()),
            )
        )
        del r, data
    dump(
        out / "result.json",
        dict(
            subject=doc["subject"],
            area=doc.get("area", "S1"),
            space=doc["space"],
            hemisphere=doc["hemisphere"],
            conditions=doc["conditions"],
            patches=k,
            xyz=common.tolist(),
            beta=profiles.tolist(),
            software=dict(
                numpy=np.__version__,
                scipy=scipy.__version__,
                sklearn=sklearn.__version__,
                nibabel=nib.__version__,
                SimpleITK=SimpleITK.Version_VersionString(),
            ),
            motion=motion,
            min_voxels=min_vox,
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            localizer=loc,
            localizer_contrast=contrast,
            weight=weight,
            depth_method="external" if depth is not None else "harmonic",
            warnings=flags,
            runs=records,
        ),
    )
    print("Exploratory output:", out, flags)


def group(paths, out, w, ref):
    recs = [read(p / "result.json") for p in paths]
    name, rows = match(recs, w, ref)
    out.mkdir(exist_ok=False, parents=True)
    tsv(
        out / "correspondence.tsv",
        ["subject", "native_id", "group_id", "depth", "cost", "assignment_gap", "flag"],
        rows,
    )
    dump(
        out / "group.json",
        dict(
            reference=name,
            weight=w,
            folders=[str(p.resolve()) for p in paths],
            warnings={r["subject"]: r["warnings"] for r in recs},
        ),
    )
    for p, r in zip(paths, recs):
        mapping = np.array([0] + [x[2] for x in rows if x[0] == r["subject"]], dtype=np.int16)
        mask = nib.load(p / "group_roi_mask.nii")
        im.save(
            out / (r["subject"] + "_group_ids.nii.gz"),
            mapping[np.asarray(mask.dataobj).astype(int)],
            mask,
        )
    print(
        "Reference", name, "Review correspondence.tsv before interpreting cross-subject identities."
    )


def transport(paths, out, w, ref):
    from .matching import soft_rows

    recs = [read(p / "result.json") for p in paths]
    refrec = next((x for x in recs if x["subject"] == ref), None)
    if refrec is None:
        raise ValueError("Use --reference with an included subject for unequal patch counts")
    rows = list(soft_rows(recs, refrec, w))
    out.mkdir(exist_ok=False, parents=True)
    tsv(
        out / "transport.tsv",
        ["subject", "native_id", "group_id", "mass", "row_weight", "relative_row_mass", "cost"],
        rows,
    )
    dump(
        out / "group.json",
        dict(
            reference=ref,
            weight=w,
            epsilon=0.08,
            penalty=0.35,
            folders=[str(p.resolve()) for p in paths],
            warnings={r["subject"]: r["warnings"] for r in recs},
        ),
    )
