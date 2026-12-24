from __future__ import annotations

from pathlib import Path
import shutil
import sys


PATH = Path("gbb/scripts/d14_joint_recovery.py")
BACKUP = Path(
    "gbb/scripts/d14_joint_recovery.py.before_late_piecewise_lr_v2"
)
PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V2"


def insert_after(text: str, anchor: str, addition: str, label: str) -> str:
    pos = text.find(anchor)
    if pos < 0:
        raise RuntimeError(f"{label}: anchor not found: {anchor!r}")
    pos += len(anchor)
    return text[:pos] + addition + text[pos:]


def main() -> None:
    if not PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {PATH.resolve()}. "
            "Run this patch from the GBB repository root."
        )

    text = PATH.read_text(encoding="utf-8")

    if PATCH_MARKER in text:
        print(
            "D14 late-piecewise LR v2 patch already present; "
            "no changes required."
        )
        return

    required = [
        'LR_SCHEDULE_PATCH_MARKER = "D14_PIECEWISE_LR_V1"',
        "D14_LR_MILESTONE_1 = 3000",
        "D14_LR_MILESTONE_2 = 5000",
        "D14_LR_GAMMA = 0.2",
        "def d14_lr_phase(",
        "def apply_adam_learning_rates(",
        '"d14_piecewise"',
        '"optimizer_protocol": {',
        'best_loss = float("inf")',
    ]
    missing = [item for item in required if item not in text]
    if missing:
        raise RuntimeError(
            "Expected the existing D14 piecewise-LR runner, but these "
            "prerequisites were missing: "
            + ", ".join(repr(x) for x in missing)
        )

    # 1. Durable patch marker.
    marker_anchor = 'LR_SCHEDULE_PATCH_MARKER = "D14_PIECEWISE_LR_V1"\n'
    text = insert_after(
        text,
        marker_anchor,
        f'LATE_SCHEDULE_PATCH_MARKER = "{PATCH_MARKER}"\n',
        "patch marker",
    )

    # 2. New late-annealing constants. Keep old 3000/5000 protocol unchanged.
    gamma_anchor = "D14_LR_GAMMA = 0.2\n"
    text = insert_after(
        text,
        gamma_anchor,
        (
            "\n"
            "# Final D14 seed-1 optimizer-development protocol.\n"
            'D14_LATE_LR_PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V2"\n'
            "D14_LATE_LR_MILESTONE_1 = 3800\n"
            "D14_LATE_LR_MILESTONE_2 = 5200\n"
            "D14_LATE_LR_GAMMA = 0.2\n"
        ),
        "late schedule constants",
    )

    # 3. Add argparse choice only inside the --lr-schedule argument region.
    lr_arg_pos = text.find('"--lr-schedule"')
    if lr_arg_pos < 0:
        raise RuntimeError("Could not find --lr-schedule argument.")
    choice_pos = text.find('"d14_piecewise",', lr_arg_pos)
    if choice_pos < 0:
        raise RuntimeError("Could not find d14_piecewise CLI choice.")
    choice_end = choice_pos + len('"d14_piecewise",')
    text = (
        text[:choice_end]
        + '\n            "d14_late_piecewise",'
        + text[choice_end:]
    )

    # 4. Replace schedule dispatcher wholesale, independent of old formatting.
    phase_start = text.find("def d14_lr_phase(")
    apply_start = text.find("def apply_adam_learning_rates(", phase_start)
    if phase_start < 0 or apply_start < 0:
        raise RuntimeError("Could not locate LR scheduling helper functions.")

    phase_function = '''def d14_lr_phase(
    step: int,
    schedule: str,
):
    """Return phase name and common multiplier for one Adam step."""

    if schedule == "constant":
        return (
            "constant",
            1.0,
        )

    if schedule == "d14_piecewise":
        milestone_1 = D14_LR_MILESTONE_1
        milestone_2 = D14_LR_MILESTONE_2
        gamma = D14_LR_GAMMA

    elif schedule == "d14_late_piecewise":
        milestone_1 = D14_LATE_LR_MILESTONE_1
        milestone_2 = D14_LATE_LR_MILESTONE_2
        gamma = D14_LATE_LR_GAMMA

    else:
        raise ValueError(
            f"Unknown LR schedule: {schedule}"
        )

    if step <= milestone_1:
        return (
            "coarse",
            1.0,
        )

    if step <= milestone_2:
        return (
            "refine",
            gamma,
        )

    return (
        "settle",
        gamma ** 2,
    )


'''
    text = text[:phase_start] + phase_function + text[apply_start:]

    # 5. Add minimum-step guard before optimizer-protocol logging.
    protocol_anchor = '    print("D14 ADAM OPTIMIZATION PROTOCOL")\n'
    protocol_pos = text.find(protocol_anchor)
    if protocol_pos < 0:
        # Fallback if the print call is line-wrapped differently: place the
        # guard immediately before the first base-LR protocol print.
        protocol_pos = text.find('    print("LR schedule:", args.lr_schedule)')
    if protocol_pos < 0:
        raise RuntimeError("Could not locate optimizer protocol logging anchor.")

    guard = '''    if (
        args.lr_schedule == "d14_late_piecewise"
        and args.steps <= D14_LATE_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_late_piecewise requires --steps > 5200 "
            "so that all three LR phases are exercised."
        )

'''
    text = text[:protocol_pos] + guard + text[protocol_pos:]

    # 6. Add new schedule logging before best-loss initialization. This avoids
    #    matching the old d14_piecewise logging block at all.
    best_anchor = '    best_loss = float("inf")\n'
    best_pos = text.find(best_anchor)
    if best_pos < 0:
        raise RuntimeError("Could not locate best_loss initialization.")

    late_logging = '''    if args.lr_schedule == "d14_late_piecewise":
        print(
            "Phase 1: steps 1-3800, multiplier 1.0"
        )
        print(
            "Phase 2: steps 3801-5200, multiplier 0.2"
        )
        print(
            "Phase 3: steps 5201+, multiplier 0.04"
        )

'''
    text = text[:best_pos] + late_logging + text[best_pos:]

    # 7. Generalize optimizer metadata. Locate it by keys rather than exact
    #    whitespace/layout.
    meta_start = text.find('            "piecewise_milestones":')
    if meta_start < 0:
        raise RuntimeError("Could not locate piecewise_milestones metadata.")

    gamma_value_pos = text.find("D14_LR_GAMMA", meta_start)
    if gamma_value_pos < 0:
        raise RuntimeError("Could not locate piecewise_gamma metadata value.")
    meta_end = text.find("\n", gamma_value_pos)
    if meta_end < 0:
        raise RuntimeError("Could not locate end of piecewise metadata block.")
    meta_end += 1

    metadata = '''            "piecewise_milestones":
                (
                    [
                        D14_LR_MILESTONE_1,
                        D14_LR_MILESTONE_2,
                    ]
                    if args.lr_schedule == "d14_piecewise"
                    else (
                        [
                            D14_LATE_LR_MILESTONE_1,
                            D14_LATE_LR_MILESTONE_2,
                        ]
                        if args.lr_schedule
                        == "d14_late_piecewise"
                        else None
                    )
                ),
            "piecewise_gamma":
                (
                    D14_LR_GAMMA
                    if args.lr_schedule == "d14_piecewise"
                    else (
                        D14_LATE_LR_GAMMA
                        if args.lr_schedule
                        == "d14_late_piecewise"
                        else None
                    )
                ),
'''
    text = text[:meta_start] + metadata + text[meta_end:]

    # 8. Sanity checks and syntax validation before writing anything.
    required_after = [
        f'LATE_SCHEDULE_PATCH_MARKER = "{PATCH_MARKER}"',
        '"d14_late_piecewise"',
        "D14_LATE_LR_MILESTONE_1 = 3800",
        "D14_LATE_LR_MILESTONE_2 = 5200",
        "D14_LATE_LR_GAMMA = 0.2",
        "Phase 1: steps 1-3800, multiplier 1.0",
        "Phase 2: steps 3801-5200, multiplier 0.2",
        "Phase 3: steps 5201+, multiplier 0.04",
        "d14_late_piecewise requires --steps > 5200",
    ]
    missing_after = [item for item in required_after if item not in text]
    if missing_after:
        raise RuntimeError(
            "Patch construction failed. Missing after patch: "
            + ", ".join(repr(x) for x in missing_after)
        )

    compile(text, str(PATH), "exec")

    if not BACKUP.exists():
        shutil.copy2(PATH, BACKUP)
        print("Backup created:", BACKUP)
    else:
        print("Existing backup preserved:", BACKUP)

    PATH.write_text(text, encoding="utf-8", newline="\n")

    print()
    print("Patched:", PATH)
    print("Patch ID:", PATCH_MARKER)
    print("D14 late-piecewise LR v2 patch: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("D14 late-piecewise LR v2 patch: FAILED")
        print(type(exc).__name__ + ":", exc)
        sys.exit(1)
