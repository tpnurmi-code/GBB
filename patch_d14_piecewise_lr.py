# patch_d14_piecewise_lr.py
from __future__ import annotations

from pathlib import Path
import shutil
import sys


PATH = Path("gbb/scripts/d14_joint_recovery.py")
BACKUP = Path(
    "gbb/scripts/d14_joint_recovery.py.before_piecewise_lr"
)

PATCH_MARKER = "D14_PIECEWISE_LR_V1"


def replace_once(
    text: str,
    old: str,
    new: str,
    *,
    label: str,
) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}."
        )
    return text.replace(old, new, 1)


def main() -> None:
    if not PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {PATH.resolve()}. "
            "Run this patch from the GBB repository root."
        )

    text = PATH.read_text(encoding="utf-8")

    if PATCH_MARKER in text:
        print(
            "D14 piecewise LR patch is already present; "
            "no changes required."
        )
        return

    required = [
        'PATCH_MARKER = "D14_STEPS_9_15_V1"',
        '"cfc.node_tau_raw"',
        '"cfc.node_drive_raw"',
        '"explicit_rbf_graph.raw_coeff"',
        'optimizer = torch.optim.Adam(',
        'Best Adam normalized loss:',
        'positive_acceptance(',
    ]
    missing = [fragment for fragment in required if fragment not in text]
    if missing:
        raise RuntimeError(
            "The D14 runner does not match the expected steps-9-15 "
            "implementation. Missing: "
            + ", ".join(repr(x) for x in missing)
        )

    # 1. Add frozen schedule constants.
    old = 'PATCH_MARKER = "D14_STEPS_9_15_V1"\n'
    new = '''PATCH_MARKER = "D14_STEPS_9_15_V1"

# D14 optimization protocol selected after the latent seed-1
# constant-LR pilot showed late Adam instability.
LR_SCHEDULE_PATCH_MARKER = "D14_PIECEWISE_LR_V1"

D14_LR_MILESTONE_1 = 3000
D14_LR_MILESTONE_2 = 5000
D14_LR_GAMMA = 0.2
'''
    text = replace_once(text, old, new, label="schedule constants")

    # 2. Add CLI selector.
    old = '''    parser.add_argument(
        "--lr-rbf",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lbfgs-steps",
'''
    new = '''    parser.add_argument(
        "--lr-rbf",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lr-schedule",
        choices=[
            "constant",
            "d14_piecewise",
        ],
        default="constant",
        help=(
            "Adam learning-rate schedule. "
            "'d14_piecewise' uses factors "
            "1.0 through step 3000, "
            "0.2 for steps 3001-5000, "
            "and 0.04 from step 5001 onward."
        ),
    )

    parser.add_argument(
        "--lbfgs-steps",
'''
    text = replace_once(text, old, new, label="CLI schedule option")

    # 3. Add schedule helpers.
    old = '''    return parser.parse_args()


def predict_stage(
'''
    new = '''    return parser.parse_args()


def d14_lr_phase(
    step: int,
    schedule: str,
):
    # Return phase name and common multiplier for one Adam step.

    if schedule == "constant":
        return (
            "constant",
            1.0,
        )

    if schedule != "d14_piecewise":
        raise ValueError(
            f"Unknown LR schedule: {schedule}"
        )

    if step <= D14_LR_MILESTONE_1:
        return (
            "coarse",
            1.0,
        )

    if step <= D14_LR_MILESTONE_2:
        return (
            "refine",
            D14_LR_GAMMA,
        )

    return (
        "settle",
        D14_LR_GAMMA ** 2,
    )


def apply_adam_learning_rates(
    optimizer,
    *,
    step: int,
    schedule: str,
    base_lrs,
):
    # Set per-family Adam LRs without resetting Adam moments.

    phase, multiplier = d14_lr_phase(
        step,
        schedule,
    )

    current_lrs = {}

    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in base_lrs:
            raise RuntimeError(
                "Unnamed or unexpected Adam parameter group: "
                f"{name!r}"
            )

        lr = (
            float(base_lrs[name])
            * float(multiplier)
        )
        group["lr"] = lr
        current_lrs[name] = lr

    return (
        phase,
        multiplier,
        current_lrs,
    )


def predict_stage(
'''
    text = replace_once(text, old, new, label="schedule helpers")

    # 4. Name Adam parameter groups and log protocol.
    old = '''    optimizer = torch.optim.Adam(
        [
            {
                "params": [tau_raw],
                "lr": args.lr_tau,
                "weight_decay": 0.0,
            },
            {
                "params": [drive_raw],
                "lr": args.lr_drive,
                "weight_decay": 0.0,
            },
            {
                "params": [rbf_raw],
                "lr": args.lr_rbf,
                "weight_decay": 0.0,
            },
        ]
    )

    best_loss = float("inf")
'''
    new = '''    optimizer = torch.optim.Adam(
        [
            {
                "name": "tau",
                "params": [tau_raw],
                "lr": args.lr_tau,
                "weight_decay": 0.0,
            },
            {
                "name": "drive",
                "params": [drive_raw],
                "lr": args.lr_drive,
                "weight_decay": 0.0,
            },
            {
                "name": "rbf",
                "params": [rbf_raw],
                "lr": args.lr_rbf,
                "weight_decay": 0.0,
            },
        ]
    )

    base_lrs = {
        "tau": float(args.lr_tau),
        "drive": float(args.lr_drive),
        "rbf": float(args.lr_rbf),
    }

    if (
        args.lr_schedule == "d14_piecewise"
        and args.steps <= D14_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_piecewise requires --steps > 5000 "
            "so that all three LR phases are exercised."
        )

    print()
    print("D14 ADAM OPTIMIZATION PROTOCOL")
    print("LR schedule:", args.lr_schedule)
    print("Base LR tau:", base_lrs["tau"])
    print("Base LR drive:", base_lrs["drive"])
    print("Base LR RBF:", base_lrs["rbf"])

    if args.lr_schedule == "d14_piecewise":
        print("Phase 1: steps 1-3000, multiplier 1.0")
        print("Phase 2: steps 3001-5000, multiplier 0.2")
        print("Phase 3: steps 5001+, multiplier 0.04")

    best_loss = float("inf")
'''
    text = replace_once(text, old, new, label="named optimizer groups")

    # 5. Apply schedule at the start of every Adam step.
    old = '''    for step in range(
        1,
        args.steps + 1,
    ):
        optimizer.zero_grad(
            set_to_none=True
        )
'''
    new = '''    previous_lr_phase = None
    current_lrs = dict(base_lrs)

    for step in range(
        1,
        args.steps + 1,
    ):

        (
            lr_phase,
            lr_multiplier,
            current_lrs,
        ) = apply_adam_learning_rates(
            optimizer,
            step=step,
            schedule=args.lr_schedule,
            base_lrs=base_lrs,
        )

        if lr_phase != previous_lr_phase:
            print()
            print(
                "Adam LR phase:",
                lr_phase,
                f"(step {step}, multiplier "
                f"{lr_multiplier:g})",
            )
            print(
                "  tau:",
                current_lrs["tau"],
                "drive:",
                current_lrs["drive"],
                "rbf:",
                current_lrs["rbf"],
            )
            previous_lr_phase = lr_phase

        optimizer.zero_grad(
            set_to_none=True
        )
'''
    text = replace_once(text, old, new, label="apply LR schedule")

    # 6. Include current LRs in progress logging.
    old = '''            print(
                f"Adam {step:4d}/"
                f"{args.steps} "
                f"normalized_loss="
                f"{current_loss:.6e} "
                f"raw_mse="
                f"{raw_mse:.6e}"
            )
'''
    new = '''            print(
                f"Adam {step:4d}/"
                f"{args.steps} "
                f"normalized_loss="
                f"{current_loss:.6e} "
                f"raw_mse="
                f"{raw_mse:.6e} "
                f"lr_tau="
                f"{current_lrs['tau']:.3e} "
                f"lr_drive="
                f"{current_lrs['drive']:.3e} "
                f"lr_rbf="
                f"{current_lrs['rbf']:.3e}"
            )
'''
    text = replace_once(text, old, new, label="LR progress logging")

    # 7. Record optimizer protocol in summary JSON.
    old = '''        "oracle_noiseless_fmri_max_abs_error": fmri_error,
        "tau_metrics": tau_metrics,
'''
    new = '''        "oracle_noiseless_fmri_max_abs_error": fmri_error,
        "optimizer_protocol": {
            "lr_schedule_patch_marker":
                LR_SCHEDULE_PATCH_MARKER,
            "adam_schedule":
                args.lr_schedule,
            "adam_steps":
                int(args.steps),
            "base_lr_tau":
                float(args.lr_tau),
            "base_lr_drive":
                float(args.lr_drive),
            "base_lr_rbf":
                float(args.lr_rbf),
            "piecewise_milestones":
                [
                    D14_LR_MILESTONE_1,
                    D14_LR_MILESTONE_2,
                ],
            "piecewise_gamma":
                D14_LR_GAMMA,
            "lbfgs_steps":
                int(args.lbfgs_steps),
            "best_adam_normalized_loss":
                float(best_loss),
        },
        "tau_metrics": tau_metrics,
'''
    text = replace_once(text, old, new, label="summary optimizer metadata")

    required_after = [
        PATCH_MARKER,
        '--lr-schedule',
        '"d14_piecewise"',
        'D14_LR_MILESTONE_1 = 3000',
        'D14_LR_MILESTONE_2 = 5000',
        'D14_LR_GAMMA = 0.2',
        'def apply_adam_learning_rates(',
        '"optimizer_protocol": {',
    ]
    missing_after = [fragment for fragment in required_after if fragment not in text]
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

    PATH.write_text(
        text,
        encoding="utf-8",
        newline="\n",
    )

    print()
    print("Patched:", PATH)
    print("Patch ID:", PATCH_MARKER)
    print()
    print("D14 piecewise LR patch: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("D14 piecewise LR patch: FAILED")
        print(type(exc).__name__ + ":", exc)
        sys.exit(1)
