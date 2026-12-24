"""One atlas export, a fresh output folder, two candidate models, no functional fitting."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--atlas", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--subject", default="sub-07")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()

    def call(script, *args):
        subprocess.run(
            [sys.executable, "-u", "-m", "gbb.scripts." + script, *map(str, args)], check=True
        )

    spec = json.loads(a.atlas.read_text(encoding="utf-8-sig"))
    a.out.mkdir(parents=True)
    for i in range(1 + int(a.repeat)):
        base = a.out / f"prepare{i}"
        call(
            "d15_localize",
            "register",
            "--root",
            a.root,
            "--subject",
            a.subject,
            "--atlas",
            a.atlas,
            "--out",
            base,
        )
        for tag, flags in [("julich", ["--julich-only"]), ("combined", [])]:
            if tag == "combined" and "regional" not in spec:
                continue
            folder = a.out / f"{tag}{i}"
            manifest = ["--manifest", a.manifest] if a.manifest else []
            call("d15_localize", "segment", "--prepared", base, "--out", folder, *flags, *manifest)
            if i:
                print("Repeat registration", tag, flush=True)
                call("d15_compare", a.out / f"{tag}0", folder)
        if "regional" in spec:
            print("Prior sensitivity", i, flush=True)
            call("d15_compare", a.out / f"julich{i}", a.out / f"combined{i}")


if __name__ == "__main__":
    main()
