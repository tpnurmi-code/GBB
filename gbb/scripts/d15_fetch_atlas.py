"""Standalone exporter. Keep siibra out of the GBB runtime environment."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import nibabel as nib
import siibra as s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--region", action="append", help="Exact Jülich name, repeat to replace right S1"
    )
    p.add_argument(
        "--oneill", action="store_true", help="Assume FSL MNI152 for left digits 2-4 (right cortex)"
    )
    a = p.parse_args()
    if a.region and a.oneill:
        p.error("Use --oneill only with default right S1")
    m = s.get_map(space="icbm 2009c", parcellation="julich 3.1", maptype="statistical")
    keys = a.region or [
        next(r for r in m.regions if r.startswith("Area " + name + " ") and r.endswith(" right"))
        for name in ["3a", "3b", "1", "2"]
    ]
    if not set(keys) <= set(m.regions):
        raise ValueError("Check region names")
    out = a.out
    out.mkdir(parents=True)
    spec = dict(
        julich=dict(
            provider="Julich-Brain",
            version="3.1",
            space="ICBM 2009c",
            template="template.nii.gz",
            maps={},
            regions={},
        )
    )
    nib.save(m.space.get_template().fetch(), out / "template.nii.gz")
    for i, key in enumerate(keys):
        name = f"area{i}"
        print(key, flush=True)
        spec["julich"]["regions"][name] = key
        spec["julich"]["maps"][name] = name + ".nii.gz"
        nib.save(m.fetch(region=key), out / (name + ".nii.gz"))
    if a.oneill:
        urls = {
            "t6.nii.gz": "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_T1w.nii.gz"
        }
        maps = {}
        for d in ["D2", "D3", "D4"]:
            maps[d] = d + ".nii.gz"
            urls[maps[d]] = (
                f"https://raw.githubusercontent.com/georgeoneill/digitAtlas/master/FPM/vol/L{d}_manual.nii.gz"
            )
        for f, url in urls.items():
            urlretrieve(url, out / f)
            nib.load(out / f).get_fdata()
        spec["regional"] = dict(
            provider="O'Neill digitAtlas",
            version="master",
            space="MNI152NLin6Asym assumed",
            template="t6.nii.gz",
            maps=maps,
            sources=urls,
        )
    for entry in spec.values():
        entry["sha256"] = {
            f: hashlib.sha256((out / f).read_bytes()).hexdigest()
            for f in [entry["template"], *entry["maps"].values()]
        }
    (out / "atlas.json").write_text(json.dumps(spec, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
