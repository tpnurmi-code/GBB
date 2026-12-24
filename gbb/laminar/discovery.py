"""ds005238 v1.0.0 discovery. Other layouts can write the same manifest."""

import json
import re

import nibabel as nib
import numpy as np

from .timing import clock, read_events, write_events


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def discover(root, out):
    root = root.resolve()
    if (root / "ds005238").exists():
        root = root / "ds005238"
    meta = json.loads((root / "dataset_description.json").read_text(encoding="utf-8-sig"))
    if not meta.get("DatasetDOI", "").endswith("ds005238.v1.0.0"):
        raise ValueError("Built-in schedule only supports ds005238 v1.0.0")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for p in sorted(root.glob("sub-*/ses-*/func/*_task-stim_run-*_cbv.nii.gz")):
        sub, ses = p.name.split("_")[:2]
        n = int(re.search("run-([0-9]+)", p.name)[1])
        fn = p.name[:-11]
        side = p.with_name(fn + "_cbv.json")
        info = json.loads(side.read_text())
        shape = nib.load(p).shape
        if "dcmmeta_shape" in info and tuple(info["dcmmeta_shape"]) != shape:
            raise ValueError(f"Sidecar shape mismatch in {p}")
        if len(shape) != 4:
            raise ValueError(f"Not 4D {p}")
        t = clock(info, shape[-1])
        if (
            len(t) < 30
            or np.max(abs(np.diff(t[::2]) - 3.873)) > 0.025
            or np.max(abs(np.diff(t)[::2] - 2.265)) > 0.025
        ):
            raise ValueError(f"Unexpected interleave at {p}. Verify volume order.")
        target = out / sub
        target.mkdir(exist_ok=True)
        events = p.with_name(fn + "_events.tsv")
        spec = (
            {"format": "table", "path": str(events)}
            if events.exists()
            else {"format": "nominal", "subject": sub, "run": n}
        )
        write_events(target / (fn + "_design.tsv"), read_events(spec))
        rec = dict(
            image=str(p),
            sidecar=str(side),
            layout="bold_first",
            discard=3,
            events=spec,
            source_id=fn,
            shape=list(shape),
            pair_s=float(np.mean(np.diff(t[1::2]))),
        )
        path = target / "manifest.json"
        if not path.exists():
            anat = sorted(
                str(x)
                for x in (p.parent.parent / "anat").glob(
                    "*_acq-highres_*_inv-2_part-mag_MP2RAGE.nii.gz"
                )
            )
            if not anat:
                raise ValueError(f"No high resolution INV2 for {sub}")
            dump(
                path,
                dict(
                    subject=sub,
                    session=ses,
                    anatomy=anat,
                    runs=[],
                    conditions=["D2", "D3", "D4"],
                    hemisphere="right",
                    localizer_contrast="bold",
                    space="native-RAS-centered",
                    patches=3,
                    radius_mm=15,
                    tissue=None,
                    roi=None,
                    depth=None,
                    common_affine=None,
                ),
            )
        doc = json.loads(path.read_text())
        if doc["session"] != ses:
            raise ValueError("Use separate manifests for different sessions")
        if any(x["source_id"] == fn for x in doc["runs"]):
            raise ValueError("Existing manifest. Use fresh output root.")
        doc["runs"].append(rec)
        dump(path, doc)
        records.append([fn, shape[-1], rec["pair_s"], spec["format"]])
    if not records:
        raise ValueError("No matching ds005238 files")
    dump(out / "inventory.json", records)
    print(len(records), "runs. Inspect manifests and reconstructed schedules in", out)
