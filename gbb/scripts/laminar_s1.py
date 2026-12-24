"""Build individual 3-depth GBB node time series. See docs/LAMINAR_S1.md."""

import argparse
from pathlib import Path

from gbb.laminar.discovery import discover
from gbb.laminar.pipeline import group, process, transport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    d = cmds.add_parser("discover")
    d.add_argument("root", type=Path)
    p = cmds.add_parser("process")
    p.add_argument("manifest", type=Path)
    p.add_argument("--localizer", type=int, default=1)
    p.add_argument("--allow-nominal", action="store_true")
    p.add_argument(
        "--no-motion", action="store_true", help="Only for prealigned data or simulations"
    )
    p.add_argument("--min-vox", type=int, default=5)
    g = cmds.add_parser("match")
    g.add_argument("folders", type=Path, nargs="+")
    g.add_argument("--reference")
    g.add_argument(
        "--soft", action="store_true", help="Use unbalanced transport with explicit reference"
    )
    for cmd in (p, g):
        cmd.add_argument("--weight", type=float, default=0.6)
    for cmd in (d, p, g):
        cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.action == "discover":
        discover(a.root, a.out)
    elif a.action == "process":
        process(
            a.manifest, a.out, a.localizer, a.allow_nominal, a.weight, not a.no_motion, a.min_vox
        )
    else:
        (transport if a.soft else group)(a.folders, a.out, a.weight, a.reference)


if __name__ == "__main__":
    main()
