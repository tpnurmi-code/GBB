from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

PATH = Path("gbb/scripts/d14_joint_recovery.py")
BACKUP = Path("gbb/scripts/d14_joint_recovery.py.before_late_piecewise_lr")
PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V1"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly one match, found {count}.")
    return text.replace(old, new, 1)


def main() -> None:
    if not PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {PATH.resolve()}. "
            "Run this patch from the GBB repository root."
        )

    text = PATH.read_text(encoding="utf-8")

    if PATCH_MARKER in text:
        print("D14 late-piecewise LR patch already present; no changes required.")
        return

    required = [
        'LR_SCHEDULE_PATCH_MARKER = "D14_PIECEWISE_LR_V1"',
        'D14_LR_MILESTONE_1 = 3000',
        'D14_LR_MILESTONE_2 = 5000',
        'D14_LR_GAMMA = 0.2',
        '"d14_piecewise"',
        'def d14_lr_phase(',
        'def apply_adam_learning_rates(',
        '"optimizer_protocol": {',
    ]
    missing = [x for x in required if x not in text]
    if missing:
        raise RuntimeError(
            "Expected piecewise-LR runner was not found. Missing: "
            + ", ".join(repr(x) for x in missing)
        )

    text = replace_once(
        text,
        '''D14_LR_MILESTONE_1 = 3000
D14_LR_MILESTONE_2 = 5000
D14_LR_GAMMA = 0.2
''',
        '''D14_LR_MILESTONE_1 = 3000
D14_LR_MILESTONE_2 = 5000
D14_LR_GAMMA = 0.2

# Final D14 seed-1 optimizer-development protocol.
D14_LATE_LR_PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V1"
D14_LATE_LR_MILESTONE_1 = 3800
D14_LATE_LR_MILESTONE_2 = 5200
D14_LATE_LR_GAMMA = 0.2
''',
        "late schedule constants",
    )

    text = replace_once(
        text,
        '''            "constant",
            "d14_piecewise",
''',
        '''            "constant",
            "d14_piecewise",
            "d14_late_piecewise",
''',
        "CLI late schedule choice",
    )

    text = replace_once(
        text,
        '''        help=(
            "Adam learning-rate schedule. "
            "'d14_piecewise' uses factors "
            "1.0 through step 3000, "
            "0.2 for steps 3001-5000, "
            "and 0.04 from step 5001 onward."
        ),
''',
        '''        help=(
            "Adam learning-rate schedule. "
            "'d14_piecewise': 1.0 through step 3000, "
            "0.2 for steps 3001-5000, 0.04 thereafter. "
            "'d14_late_piecewise': 1.0 through step 3800, "
            "0.2 for steps 3801-5200, 0.04 thereafter."
        ),
''',
        "CLI help text",
    )

    pattern = re.compile(
        r"def d14_lr_phase\(\n.*?\n\ndef apply_adam_learning_rates\(",
        flags=re.DOTALL,
    )
    replacement = '''def d14_lr_phase(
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


def apply_adam_learning_rates('''
    text, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise RuntimeError("Could not uniquely replace d14_lr_phase().")

    text = replace_once(
        text,
        '''    if (
        args.lr_schedule == "d14_piecewise"
        and args.steps <= D14_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_piecewise requires --steps > 5000 "
            "so that all three LR phases are exercised."
        )
''',
        '''    if (
        args.lr_schedule == "d14_piecewise"
        and args.steps <= D14_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_piecewise requires --steps > 5000 "
            "so that all three LR phases are exercised."
        )

    if (
        args.lr_schedule == "d14_late_piecewise"
        and args.steps <= D14_LATE_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_late_piecewise requires --steps > 5200 "
            "so that all three LR phases are exercised."
        )
''',
        "minimum-step guard",
    )

    text = replace_once(
        text,
        '''    if args.lr_schedule == "d14_piecewise":
        print(
            "Phase 1: steps 1-3000, multiplier 1.0"
        )
        print(
            "Phase 2: steps 3001-5000, multiplier 0.2"
        )
        print(
            "Phase 3: steps 5001+, multiplier 0.04"
        )
''',
        '''    if args.lr_schedule == "d14_piecewise":
        print(
            "Phase 1: steps 1-3000, multiplier 1.0"
        )
        print(
            "Phase 2: steps 3001-5000, multiplier 0.2"
        )
        print(
            "Phase 3: steps 5001+, multiplier 0.04"
        )

    elif args.lr_schedule == "d14_late_piecewise":
        print(
            "Phase 1: steps 1-3800, multiplier 1.0"
        )
        print(
            "Phase 2: steps 3801-5200, multiplier 0.2"
        )
        print(
            "Phase 3: steps 5201+, multiplier 0.04"
        )
''',
        "late schedule logging",
    )

    text = replace_once(
        text,
        '''            "piecewise_milestones":
                [
                    D14_LR_MILESTONE_1,
                    D14_LR_MILESTONE_2,
                ],
            "piecewise_gamma":
                D14_LR_GAMMA,
''',
        '''            "piecewise_milestones":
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
                        if args.lr_schedule == "d14_late_piecewise"
                        else None
                    )
                ),
            "piecewise_gamma":
                (
                    D14_LR_GAMMA
                    if args.lr_schedule == "d14_piecewise"
                    else (
                        D14_LATE_LR_GAMMA
                        if args.lr_schedule == "d14_late_piecewise"
                        else None
                    )
                ),
''',
        "summary schedule metadata",
    )

    required_after = [
        PATCH_MARKER,
        '"d14_late_piecewise"',
        'D14_LATE_LR_MILESTONE_1 = 3800',
        'D14_LATE_LR_MILESTONE_2 = 5200',
        'D14_LATE_LR_GAMMA = 0.2',
    ]
    missing_after = [x for x in required_after if x not in text]
    if missing_after:
        raise RuntimeError(
            "Patch construction failed. Missing: "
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
    print("D14 late-piecewise LR patch: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("D14 late-piecewise LR patch: FAILED")
        print(type(exc).__name__ + ":", exc)
        sys.exit(1)
