"""D14 joint recovery of tau, intrinsic drive, and nonlinear RBF interactions."""

from __future__ import annotations

import argparse
import math
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from gbb.scripts.d14_anneal import Anneal
from gbb.analysis.d13_rbf_metrics import (
    d13_metrics,
    functions_from_coefficients,
)
from gbb.analysis.synthetic_recovery import (
    compute_recovery_metrics,
)
from gbb.config import activate_config
from gbb.scripts.d9_generator_matched_drive import (
    load_runs,
    normalized_mse,
    observe_exact,
    split_runs,
    stack_runs,
)


PATCH_MARKER = "D14_CONVERGENCE_CONTROL_V2"

# D14 optimization protocol selected after the latent seed-1
# constant-LR pilot showed late Adam instability.
LR_SCHEDULE_PATCH_MARKER = "D14_PIECEWISE_LR_V1"
LATE_SCHEDULE_PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V2"

D14_LR_MILESTONE_1 = 3000
D14_LR_MILESTONE_2 = 5000
D14_LR_GAMMA = 0.2

# Final D14 seed-1 optimizer-development protocol.
D14_LATE_LR_PATCH_MARKER = "D14_LATE_PIECEWISE_LR_V2"
D14_LATE_LR_MILESTONE_1 = 3800
D14_LATE_LR_MILESTONE_2 = 5200
D14_LATE_LR_GAMMA = 0.2

# Ground-truth-blind convergence defaults for the confirmatory D14
# protocol. Convergence stopping is opt-in via --min-steps so that
# historical fixed-budget commands remain exactly fixed-budget runs.
D14_CONVERGENCE_CHECK_EVERY = 500
D14_CONVERGENCE_PATIENCE = 3
D14_CONV_LOSS_REL = 5e-3
D14_CONV_TAU_RMS = 5e-4
D14_CONV_DRIVE_RMS = 5e-5
D14_CONV_FUNCTION_RMS = 5e-5
D14_CHECKPOINT_EVERY = 0
D14_CONV_GRID_MIN = -0.85
D14_CONV_GRID_MAX = 0.85
D14_CONV_GRID_POINTS = 221


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--stage",
        choices=[
            "latent",
            "noiseless_fmri",
        ],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=2500,
        help=(
            "Maximum Adam steps. With --min-steps omitted this remains "
            "a fixed training budget."
        ),
    )

    parser.add_argument(
        "--min-steps",
        type=int,
        default=None,
        help=(
            "Enable ground-truth-blind convergence stopping after this "
            "minimum number of Adam steps. Example: --steps 20000 "
            "--min-steps 10000."
        ),
    )

    parser.add_argument(
        "--convergence-check-every",
        type=int,
        default=D14_CONVERGENCE_CHECK_EVERY,
        help="Check prediction/mechanism stability every N Adam steps.",
    )

    parser.add_argument(
        "--convergence-patience",
        type=int,
        default=D14_CONVERGENCE_PATIENCE,
        help=(
            "Require this many consecutive stable convergence checks "
            "after --min-steps before stopping."
        ),
    )

    parser.add_argument(
        "--conv-loss-rel",
        type=float,
        default=D14_CONV_LOSS_REL,
        help="Maximum relative prediction-loss change for stability.",
    )

    parser.add_argument(
        "--conv-tau-rms",
        type=float,
        default=D14_CONV_TAU_RMS,
        help="Maximum RMS tau change (seconds) between checks.",
    )

    parser.add_argument(
        "--conv-drive-rms",
        type=float,
        default=D14_CONV_DRIVE_RMS,
        help="Maximum RMS intrinsic-drive change between checks.",
    )

    parser.add_argument(
        "--conv-function-rms",
        type=float,
        default=D14_CONV_FUNCTION_RMS,
        help=(
            "Maximum RMS realized RBF-function change between checks."
        ),
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=D14_CHECKPOINT_EVERY,
        help=(
            "Atomically save an Adam checkpoint every N steps. "
            "Set 0 to disable checkpointing."
        ),
    )

    parser.add_argument(
        "--lr-tau",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--lr-drive",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--lr-rbf",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lr-schedule",
        choices=[
            "constant",
            "d14_piecewise",
            "d14_late_piecewise",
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
        type=int,
        default=100,
    )

    parser.add_argument(
        "--parity-tol",
        type=float,
        default=5e-7,
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument("--adaptive-stop", action="store_true",
                        help="Anneal once, then stop on stable mechanisms and best-loss plateau.")
    parser.add_argument("--loss-target", type=float, default=None,
                        help="With --adaptive-stop require sustained normalized training MSE "
                             "at or below this value instead of a plateau.")
    return parser.parse_args()


def d14_lr_phase(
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
    model,
    sensory,
    latent_truth,
    fmri_truth,
    kernels,
    amplitude,
    *,
    dt,
    tr,
    stage,
):

    predicted_latent = (
        model.forward_explicit_rbf_sequence(
            sensory,
            dt=dt,
        )
    )

    if stage == "latent":
        return (
            predicted_latent,
            latent_truth,
        )

    predicted_fmri = observe_exact(
        predicted_latent,
        kernels,
        amplitude,
        tr=tr,
        dt=dt,
        n_scans=fmri_truth.shape[1],
    )

    return (
        predicted_fmri,
        fmri_truth,
    )


def joint_state(
    tau_raw,
    drive_raw,
    rbf_raw,
):
    return {
        "tau": tau_raw.detach().clone(),
        "drive": drive_raw.detach().clone(),
        "rbf": rbf_raw.detach().clone(),
    }


def restore_joint_state(
    state,
    tau_raw,
    drive_raw,
    rbf_raw,
) -> None:
    with torch.no_grad():
        tau_raw.copy_(state["tau"])
        drive_raw.copy_(state["drive"])
        rbf_raw.copy_(state["rbf"])


def project_joint_parameters(
    drive_raw,
    rbf_raw,
    diagonal,
) -> None:
    """Apply only the pre-specified D14 parameter-domain safeguards."""

    with torch.no_grad():
        drive_raw.clamp_(
            -2.0,
            2.0,
        )
        rbf_raw.clamp_(
            -0.5,
            0.5,
        )
        rbf_raw[
            diagonal,
            diagonal,
            :,
        ] = 0.0


def convergence_snapshot(
    model,
    eval_grid,
    centers,
    sigma,
):
    """Return ground-truth-blind physical/mechanistic state."""

    with torch.no_grad():
        tau = (
            model.tau_values
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

        drive = (
            model.intrinsic_drive
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

        coeff = (
            model.explicit_rbf_coefficients
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

    functions = functions_from_coefficients(
        coeff,
        eval_grid,
        centers,
        sigma,
    )

    return {
        "tau": tau,
        "drive": drive,
        "functions": functions,
    }


def rms_change(
    current,
    previous,
) -> float:
    """RMS change between two same-shaped numeric arrays."""

    current = np.asarray(
        current,
        dtype=np.float64,
    )
    previous = np.asarray(
        previous,
        dtype=np.float64,
    )

    if current.shape != previous.shape:
        raise ValueError(
            "Convergence arrays must have matching shapes: "
            f"{current.shape} != {previous.shape}"
        )

    return float(
        np.sqrt(
            np.mean(
                (
                    current
                    - previous
                )
                ** 2
            )
        )
    )


def convergence_diagnostics(
    current_snapshot,
    previous_snapshot,
    *,
    current_loss: float,
    previous_loss: float,
):
    """Compute ground-truth-blind convergence diagnostics."""

    loss_relative_change = abs(
        float(current_loss)
        - float(previous_loss)
    ) / max(
        abs(float(previous_loss)),
        1e-30,
    )

    return {
        "loss_relative_change": float(
            loss_relative_change
        ),
        "tau_rms_change": rms_change(
            current_snapshot["tau"],
            previous_snapshot["tau"],
        ),
        "drive_rms_change": rms_change(
            current_snapshot["drive"],
            previous_snapshot["drive"],
        ),
        "function_rms_change": rms_change(
            current_snapshot["functions"],
            previous_snapshot["functions"],
        ),
    }


def convergence_is_stable(
    diagnostics,
    *,
    loss_relative_threshold: float,
    tau_rms_threshold: float,
    drive_rms_threshold: float,
    function_rms_threshold: float,
) -> bool:
    """Return True only when every convergence diagnostic is stable."""

    return bool(
        diagnostics["loss_relative_change"]
        < loss_relative_threshold
        and diagnostics["tau_rms_change"]
        < tau_rms_threshold
        and diagnostics["drive_rms_change"]
        < drive_rms_threshold
        and diagnostics["function_rms_change"]
        < function_rms_threshold
    )


def _cpu_joint_state(state):
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
    }


def atomic_torch_save(
    payload,
    path: Path,
) -> None:
    """Write a torch checkpoint atomically when the filesystem permits."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    torch.save(
        payload,
        temporary_path,
    )

    temporary_path.replace(
        path
    )


def positive_acceptance(
    tau_metrics,
    drive_metrics,
    graph_metrics,
):
    """Pre-registered D14 positive matched-recovery criteria."""

    tau_checks = {
        "pearson_r>=0.95": (
            tau_metrics["pearson_r"] >= 0.95
        ),
        "lin_ccc>=0.95": (
            tau_metrics["lin_ccc"] >= 0.95
        ),
        "slope_in_[0.85,1.15]": (
            0.85
            <= tau_metrics["regression_slope"]
            <= 1.15
        ),
        "mae<0.25_s": (
            tau_metrics["mae"] < 0.25
        ),
    }

    drive_checks = {
        "pearson_r>=0.95": (
            drive_metrics["pearson_r"] >= 0.95
        ),
        "lin_ccc>=0.95": (
            drive_metrics["lin_ccc"] >= 0.95
        ),
        "slope_in_[0.85,1.15]": (
            0.85
            <= drive_metrics["regression_slope"]
            <= 1.15
        ),
        "mae<0.04": (
            drive_metrics["mae"] < 0.04
        ),
        "sign_accuracy==1": (
            drive_metrics["sign_accuracy"] == 1.0
        ),
    }

    graph_checks = {
        "auroc>=0.99": (
            graph_metrics["auroc"] >= 0.99
        ),
        "auprc>=0.95": (
            graph_metrics["auprc"] >= 0.95
        ),
        "precision_at_k==1": (
            graph_metrics["precision_at_k"] == 1.0
        ),
        "recall_at_k==1": (
            graph_metrics["recall_at_k"] == 1.0
        ),
        "edge_function_r>=0.99": (
            graph_metrics[
                "edge_function_pearson_r"
            ]
            >= 0.99
        ),
        "edge_function_ccc>=0.98": (
            graph_metrics[
                "edge_function_ccc"
            ]
            >= 0.98
        ),
        "edge_function_rmse<0.002": (
            graph_metrics[
                "edge_function_rmse"
            ]
            < 2e-3
        ),
        "local_gain_r>=0.98": (
            graph_metrics[
                "local_gain_pearson_r"
            ]
            >= 0.98
        ),
        "local_gain_slope_in_[0.85,1.15]": (
            0.85
            <= graph_metrics[
                "local_gain_slope"
            ]
            <= 1.15
        ),
        "orientation_sign_accuracy==1": (
            graph_metrics[
                "orientation_sign_accuracy"
            ]
            == 1.0
        ),
        "nonedge_function_rms<0.001": (
            graph_metrics[
                "nonedge_function_rms"
            ]
            < 1e-3
        ),
    }

    tau_pass = all(
        bool(value)
        for value in tau_checks.values()
    )
    drive_pass = all(
        bool(value)
        for value in drive_checks.values()
    )
    graph_pass = all(
        bool(value)
        for value in graph_checks.values()
    )

    return {
        "tau_checks": tau_checks,
        "drive_checks": drive_checks,
        "graph_checks": graph_checks,
        "tau_pass": tau_pass,
        "drive_pass": drive_pass,
        "graph_pass": graph_pass,
        "global_pass": (
            tau_pass
            and drive_pass
            and graph_pass
        ),
    }


def _json_safe_checks(checks):
    """Convert numpy/bool-like values to ordinary JSON booleans."""
    return {
        key: bool(value)
        for key, value in checks.items()
    }


def main() -> None:

    args = parse_args()

    if args.steps <= 0:
        raise ValueError(
            "--steps must be positive."
        )

    convergence_enabled = (
        args.min_steps is not None
    )

    controller = None
    if args.adaptive_stop:
        if not convergence_enabled or args.lr_schedule != "d14_late_piecewise":
            raise ValueError("--adaptive-stop needs --min-steps and d14_late_piecewise")
        controller = Anneal(args.convergence_patience, args.conv_loss_rel, args.loss_target)
        print("Adaptive stop enabled. Normalized loss target:", args.loss_target)
    elif args.loss_target is not None:
        raise ValueError("--loss-target requires --adaptive-stop")

    if convergence_enabled:
        if args.min_steps <= 0:
            raise ValueError(
                "--min-steps must be positive."
            )
        if args.min_steps > args.steps:
            raise ValueError(
                "--min-steps cannot exceed --steps."
            )
        if args.convergence_check_every <= 0:
            raise ValueError(
                "--convergence-check-every must be positive."
            )
        if args.convergence_patience <= 0:
            raise ValueError(
                "--convergence-patience must be positive."
            )

        if args.min_steps % args.convergence_check_every != 0:
            raise ValueError("--min-steps must align with the check interval.")
        if (args.min_steps + args.convergence_patience * args.convergence_check_every
                > args.steps):
            raise ValueError("Insufficient budget for the convergence patience window.")

        convergence_thresholds = {
            "loss_relative": float(
                args.conv_loss_rel
            ),
            "tau_rms": float(
                args.conv_tau_rms
            ),
            "drive_rms": float(
                args.conv_drive_rms
            ),
            "function_rms": float(
                args.conv_function_rms
            ),
        }

        if any(
            value < 0.0
            for value
            in convergence_thresholds.values()
        ):
            raise ValueError(
                "Convergence thresholds must be non-negative."
            )
    else:
        convergence_thresholds = None

    if args.checkpoint_every < 0:
        raise ValueError(
            "--checkpoint-every must be >= 0."
        )

    data = (
        args.data
        .expanduser()
        .resolve()
    )

    output = (
        args.output
        .expanduser()
        .resolve()
    )

    prefix = (
        f"D14_{args.stage}_"
        f"seed{args.seed:02d}"
    )

    checkpoint_path = (
        output
        / f"{prefix}_adam_checkpoint.pt"
    )

    if (
        args.checkpoint_every > 0
        and checkpoint_path.exists()
        and not args.overwrite
    ):
        raise FileExistsError(
            "D14 Adam checkpoint already exists. "
            "Use --overwrite or choose another output directory."
        )

    torch.manual_seed(
        args.seed
    )
    np.random.seed(
        args.seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed
        )

    activate_config(
        args.config,
        data_dir=data,
    )

    from gbb.config import config as c
    from gbb.models.mesocort_gbb import (
        MesocortGBB,
    )

    device = torch.device(
        args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    gt_path = (
        data
        / "ground_truth"
        / "mechanistic_ground_truth.npz"
    )

    with np.load(
        gt_path,
        allow_pickle=False,
    ) as gt:

        truth_tau_np = np.asarray(
            gt["tau_seconds"],
            dtype=np.float64,
        ).reshape(-1)

        truth_drive_np = np.asarray(
            gt["intrinsic_drive"],
            dtype=np.float64,
        ).reshape(-1)

        truth_coeff_np = np.asarray(
            gt[
                "rbf_connectivity_coefficients"
            ],
            dtype=np.float64,
        )

        centers_np = np.asarray(
            gt["rbf_centers"],
            dtype=np.float64,
        )

        sigma = float(
            np.asarray(
                gt["rbf_sigma"]
            ).reshape(-1)[0]
        )

        stimulus_gain_np = np.asarray(
            gt["stimulus_gain"],
            dtype=np.float64,
        )

        kernels_np = np.asarray(
            gt["hrf_kernels"],
            dtype=np.float64,
        )

        amplitude_np = np.asarray(
            gt["hrf_amplitude"],
            dtype=np.float64,
        ).reshape(-1)

    n_nodes = int(
        truth_coeff_np.shape[0]
    )

    if truth_tau_np.shape != (n_nodes,):
        raise RuntimeError(
            "D14 tau truth shape mismatch: "
            f"{truth_tau_np.shape}"
        )

    if truth_drive_np.shape != (n_nodes,):
        raise RuntimeError(
            "D14 drive truth shape mismatch: "
            f"{truth_drive_np.shape}"
        )

    manifest = json.loads(
        (
            data
            / "ground_truth"
            / "ground_truth_manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    generator_config = manifest["config"]

    if not bool(
        generator_config.get(
            "d14_joint",
            False,
        )
    ):
        raise RuntimeError(
            "Dataset is not a D14 joint benchmark."
        )

    benchmark_mode = str(
        generator_config.get(
            "mode",
            "positive",
        )
    )

    dt = float(
        generator_config["neural_dt"]
    )
    tr = float(
        generator_config["tr"]
    )

    eval_grid_np = np.linspace(
        float(
            generator_config[
                "function_eval_min"
            ]
        ),
        float(
            generator_config[
                "function_eval_max"
            ]
        ),
        221,
        dtype=np.float64,
    )

    required = {
        "explicit RBF": (
            c.GRAPH_MODE
            == "explicit_rbf"
        ),
        "graph_mix=1": (
            abs(
                float(c.GRAPH_MIX)
                - 1.0
            )
            < 1e-12
        ),
        "fixed gate": bool(
            c.CFC_FIX_GATE_TO_ONE
        ),
        "tau not fixed": not bool(
            c.CFC_FIX_TAU_TO_CONSTANT
        ),
        "explicit node tau": bool(
            c.CFC_USE_EXPLICIT_NODE_TAU
        ),
        "no node bias": bool(
            c.CFC_DISABLE_NODE_BIAS
        ),
        "explicit drive": bool(
            c.CFC_USE_EXPLICIT_NODE_DRIVE
        ),
        "drive not fixed": not bool(
            c.CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT
        ),
        "protected state": bool(
            c.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION
        ),
        "zero h0": not bool(
            c.CFC_INITIAL_HIDDEN_FROM_CONTEXT
        ),
        "no context drive": not bool(
            c.CFC_USE_EXTRACTOR_CONTEXT_IN_DRIVE
        ),
        "no fMRI step": not bool(
            c.CFC_USE_FMRI_STEP_INPUT
        ),
        "no residual": not bool(
            c.CFC_RESIDUAL_PREDICTION_FROM_LAST_FMRI
        ),
        "two-channel CfC": (
            int(c.CFC_BACKBONE_UNITS)
            == 2
        ),
        "basis count": (
            int(c.EXPLICIT_RBF_NUM_BASIS)
            == truth_coeff_np.shape[2]
        ),
        "sigma": (
            abs(
                float(c.EXPLICIT_RBF_SIGMA)
                - sigma
            )
            < 1e-12
        ),
    }

    failed = [
        key
        for key, passed
        in required.items()
        if not passed
    ]

    if failed:
        raise RuntimeError(
            "D14 configuration preflight "
            f"failed: {failed}"
        )

    print()
    print(
        "D14 CONFIGURATION PREFLIGHT: PASS"
    )
    print(
        "Benchmark mode:",
        benchmark_mode,
    )

    runs = load_runs(
        data,
        n_nodes=n_nodes,
        sensory_mask=np.ones(
            n_nodes,
            dtype=np.float64,
        ),
        stimulus_gain=stimulus_gain_np,
        device=device,
    )

    train_runs, test_runs = split_runs(
        runs,
        args.split_seed,
    )

    (
        train_latent,
        train_sensory,
        train_fmri,
        _,
    ) = stack_runs(train_runs)

    (
        test_latent,
        test_sensory,
        test_fmri,
        _,
    ) = stack_runs(test_runs)

    (
        all_latent,
        all_sensory,
        all_fmri,
        _,
    ) = stack_runs(runs)

    model = MesocortGBB(
        num_nodes=n_nodes,
        time_points=int(
            train_latent.shape[1]
        ),
        freeze_extractor=True,
        sensory_mask=torch.ones(
            n_nodes,
            1,
        ),
        model_type=c.MODEL_TYPE,
        hidden_dim=int(
            c.FEAT_EXT_HIDDEN
        ),
        use_hemodynamic_head=False,
        allow_all_nodes=True,
    )

    model = model.to(
        device=device,
        dtype=torch.float64,
    )
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if model.explicit_rbf_graph is None:
        raise RuntimeError(
            "Explicit RBF graph missing."
        )

    # Separate model-side convergence basis from generator-side scoring.
    conv_centers = model.explicit_rbf_graph.centers.detach().cpu().numpy().copy()
    conv_sigma = float(model.explicit_rbf_graph.sigma)
    conv_grid = np.linspace(D14_CONV_GRID_MIN, D14_CONV_GRID_MAX,
                            D14_CONV_GRID_POINTS, dtype=np.float64)
    if conv_centers.shape != centers_np.shape or not np.allclose(
        conv_centers, centers_np, rtol=0.0, atol=1e-7
    ):
        raise RuntimeError("D14 configuration preflight: RBF centers differ.")

    tau_raw = model.cfc.node_tau_raw
    drive_raw = model.cfc.node_drive_raw
    rbf_raw = (
        model
        .explicit_rbf_graph
        .raw_coeff
    )

    if tau_raw is None:
        raise RuntimeError(
            "D14 node_tau_raw missing."
        )

    if drive_raw is None:
        raise RuntimeError(
            "D14 node_drive_raw missing."
        )

    tau_raw.requires_grad_(True)
    drive_raw.requires_grad_(True)
    rbf_raw.requires_grad_(True)

    trainable = [
        name
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    ]

    expected_trainable = [
        "cfc.node_drive_raw",
        "cfc.node_tau_raw",
        "explicit_rbf_graph.raw_coeff",
    ]

    print(
        "Trainable parameters:",
        trainable,
    )

    if sorted(trainable) != sorted(
        expected_trainable
    ):
        raise RuntimeError(
            "Unexpected D14 trainable parameters: "
            f"{trainable}"
        )

    truth_tau = torch.as_tensor(
        truth_tau_np,
        dtype=torch.float64,
        device=device,
    )
    truth_drive = torch.as_tensor(
        truth_drive_np,
        dtype=torch.float64,
        device=device,
    )
    truth_coeff = torch.as_tensor(
        truth_coeff_np,
        dtype=torch.float64,
        device=device,
    )
    kernels = torch.as_tensor(
        kernels_np,
        dtype=torch.float64,
        device=device,
    )
    amplitude = torch.as_tensor(
        amplitude_np,
        dtype=torch.float64,
        device=device,
    )

    # ========================================================
    # D14-0 JOINT ORACLE PARITY
    # ========================================================

    initial_state = joint_state(
        tau_raw,
        drive_raw,
        rbf_raw,
    )

    if torch.any(
        truth_drive <= -1.0
    ) or torch.any(
        truth_drive >= 1.0
    ):
        raise RuntimeError(
            "D14 intrinsic-drive truth must lie "
            "strictly inside (-1, 1)."
        )

    with torch.no_grad():
        tau_raw.copy_(
            model.cfc._tau_to_raw(
                truth_tau
            )
        )
        drive_raw.copy_(
            torch.atanh(
                truth_drive
            )
        )
        rbf_raw.copy_(
            truth_coeff
        )

        oracle_latent = (
            model.forward_explicit_rbf_sequence(
                all_sensory,
                dt=dt,
            )
        )

        oracle_fmri = observe_exact(
            oracle_latent,
            kernels,
            amplitude,
            tr=tr,
            dt=dt,
            n_scans=all_fmri.shape[1],
        )

        latent_error = float(
            torch.max(
                torch.abs(
                    oracle_latent
                    - all_latent
                )
            ).item()
        )

        fmri_error = float(
            torch.max(
                torch.abs(
                    oracle_fmri
                    - all_fmri
                )
            ).item()
        )

    restore_joint_state(
        initial_state,
        tau_raw,
        drive_raw,
        rbf_raw,
    )

    print()
    print(
        "D14-0 JOINT ORACLE PARITY"
    )
    print(
        "Oracle latent max abs error:",
        latent_error,
    )
    print(
        "Oracle noiseless-fMRI max abs error:",
        fmri_error,
    )

    if (
        latent_error > args.parity_tol
        or fmri_error > args.parity_tol
    ):
        raise RuntimeError(
            "D14-0 joint parity FAILED."
        )

    print(
        "D14-0 joint generator parity: PASS"
    )

    # ========================================================
    # JOINT ADAM
    # ========================================================

    optimizer = torch.optim.Adam(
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
    if (
        args.lr_schedule == "d14_late_piecewise"
        and args.steps <= D14_LATE_LR_MILESTONE_2
    ):
        raise ValueError(
            "d14_late_piecewise requires --steps > 5200 "
            "so that all three LR phases are exercised."
        )

    print("D14 ADAM OPTIMIZATION PROTOCOL")
    print("LR schedule:", args.lr_schedule)
    print("Base LR tau:", base_lrs["tau"])
    print("Base LR drive:", base_lrs["drive"])
    print("Base LR RBF:", base_lrs["rbf"])

    if args.lr_schedule == "d14_piecewise":
        print("Phase 1: steps 1-3000, multiplier 1.0")
        print("Phase 2: steps 3001-5000, multiplier 0.2")
        print("Phase 3: steps 5001+, multiplier 0.04")

    if args.lr_schedule == "d14_late_piecewise":
        print(
            "Phase 1: steps 1-3800, multiplier 1.0"
        )
        print(
            "Phase 2: steps 3801-5200, multiplier 0.2"
        )
        print(
            "Phase 3: steps 5201+, multiplier 0.04"
        )

    if convergence_enabled:
        print()
        print("D14 CONVERGENCE CONTROL")
        print("Minimum Adam steps:", args.min_steps)
        print("Maximum Adam steps:", args.steps)
        print(
            "Convergence check every:",
            args.convergence_check_every,
        )
        print(
            "Convergence patience:",
            args.convergence_patience,
        )
        print(
            "Loss relative-change threshold:",
            args.conv_loss_rel,
        )
        print(
            "Tau RMS-change threshold:",
            args.conv_tau_rms,
        )
        print(
            "Drive RMS-change threshold:",
            args.conv_drive_rms,
        )
        print(
            "Function RMS-change threshold:",
            args.conv_function_rms,
        )
    else:
        print()
        print(
            "D14 convergence control: disabled "
            "(fixed Adam budget)."
        )

    if args.checkpoint_every > 0:
        print(
            "Adam checkpoint every:",
            args.checkpoint_every,
        )
        print(
            "Adam checkpoint path:",
            checkpoint_path,
        )

    best_loss = float("inf")
    best_adam_step = 0
    best_state = joint_state(
        tau_raw,
        drive_raw,
        rbf_raw,
    )

    diagonal = torch.arange(
        n_nodes,
        device=device,
    )

    previous_lr_phase = None
    current_lrs = dict(base_lrs)

    previous_conv_snapshot = None
    previous_conv_loss = None
    stable_checks = 0
    convergence_history = []

    actual_adam_steps = 0
    stop_reason = (
        "max_steps"
        if convergence_enabled
        else "fixed_steps"
    )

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

        if controller and controller.start is not None:
            lr_phase = "adaptive_fine"
            lr_multiplier *= 0.2
            for group in optimizer.param_groups:
                group["lr"] *= 0.2  # base schedule is reapplied every step
                current_lrs[group["name"]] = group["lr"]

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

        prediction, target = predict_stage(
            model,
            train_sensory,
            train_latent,
            train_fmri,
            kernels,
            amplitude,
            dt=dt,
            tr=tr,
            stage=args.stage,
        )

        loss = normalized_mse(
            prediction,
            target,
        )

        current_loss = float(
            loss.item()
        )

        if controller and not math.isfinite(current_loss):
            raise FloatingPointError(f"Nonfinite Adam loss at {step}")
        # Store the state that actually produced current_loss.
        if current_loss < best_loss:
            best_loss = current_loss
            best_adam_step = step - 1
            best_state = joint_state(
                tau_raw,
                drive_raw,
                rbf_raw,
            )

        loss.backward()
        optimizer.step()

        project_joint_parameters(
            drive_raw,
            rbf_raw,
            diagonal,
        )

        actual_adam_steps = step
        should_stop = False

        if (
            convergence_enabled
            and step
            % args.convergence_check_every
            == 0
        ):
            with torch.no_grad():
                check_prediction, check_target = (
                    predict_stage(
                        model,
                        train_sensory,
                        train_latent,
                        train_fmri,
                        kernels,
                        amplitude,
                        dt=dt,
                        tr=tr,
                        stage=args.stage,
                    )
                )

                check_loss = float(
                    normalized_mse(
                        check_prediction,
                        check_target,
                    ).item()
                )

            # Unlike the ordinary per-step best-state check above,
            # this loss corresponds to the state *after* optimizer.step().
            if check_loss < best_loss:
                best_loss = check_loss
                best_adam_step = step
                best_state = joint_state(
                    tau_raw,
                    drive_raw,
                    rbf_raw,
                )

            snapshot = convergence_snapshot(
                model,
                conv_grid,
                conv_centers,
                conv_sigma,
            )

            diagnostics = None
            stable = False

            if (
                previous_conv_snapshot
                is not None
                and previous_conv_loss
                is not None
            ):
                diagnostics = convergence_diagnostics(
                    snapshot,
                    previous_conv_snapshot,
                    current_loss=check_loss,
                    previous_loss=previous_conv_loss,
                )

                stable = convergence_is_stable(
                    diagnostics,
                    loss_relative_threshold=(
                        args.conv_loss_rel
                    ),
                    tau_rms_threshold=(
                        args.conv_tau_rms
                    ),
                    drive_rms_threshold=(
                        args.conv_drive_rms
                    ),
                    function_rms_threshold=(
                        args.conv_function_rms
                    ),
                )

            # The checkpoint at exactly --min-steps is the baseline.
            # Stability patience starts only with later checkpoints, so
            # patience=3 and check_every=500 means at least 1500 steps
            # of post-minimum stability evidence before stopping.
            eligible_for_stopping = (
                step > args.min_steps
            )

            if controller:
                ready = bool(
                    eligible_for_stopping and step > D14_LATE_LR_MILESTONE_2
                    and diagnostics is not None
                    and diagnostics["tau_rms_change"] < args.conv_tau_rms
                    and diagnostics["drive_rms_change"] < args.conv_drive_rms
                    and diagnostics["function_rms_change"] < args.conv_function_rms
                )
                stable = controller.check(step, ready, check_loss, best_loss)
                print(f"ADAPT step={step} ready={ready} best={best_loss:.8e} "
                      f"drop={controller.start} streak={controller.streak}")

            if eligible_for_stopping:
                if stable:
                    stable_checks += 1
                else:
                    stable_checks = 0
            else:
                stable_checks = 0

            history_entry = {
                "step": int(step),
                "normalized_loss": float(
                    check_loss
                ),
                "eligible_for_stopping": bool(
                    eligible_for_stopping
                ),
                "stable": bool(stable),
                "stable_checks": int(
                    stable_checks
                ),
            }

            if diagnostics is None:
                history_entry.update(
                    {
                        "loss_relative_change": None,
                        "tau_rms_change": None,
                        "drive_rms_change": None,
                        "function_rms_change": None,
                    }
                )
            else:
                history_entry.update(
                    diagnostics
                )

            if controller:
                history_entry.update(mechanisms_ready=ready, best_loss=float(best_loss),
                                     best_step=int(best_adam_step), anneal_step=controller.start,
                                     lr_multiplier=float(lr_multiplier), reference=controller.reference,
                                     loss_target=controller.target, rule=controller.reason)
            convergence_history.append(
                history_entry
            )

            if diagnostics is None:
                print(
                    "CONVERGENCE",
                    f"step={step}",
                    f"loss={check_loss:.6e}",
                    "baseline",
                )
            else:
                print(
                    "CONVERGENCE",
                    f"step={step}",
                    f"loss={check_loss:.6e}",
                    "loss_delta="
                    f"{diagnostics['loss_relative_change']:.3e}",
                    "tau_delta="
                    f"{diagnostics['tau_rms_change']:.3e}",
                    "drive_delta="
                    f"{diagnostics['drive_rms_change']:.3e}",
                    "function_delta="
                    f"{diagnostics['function_rms_change']:.3e}",
                    f"stable={stable}",
                    "patience="
                    f"{stable_checks}/"
                    f"{args.convergence_patience}",
                )

            previous_conv_snapshot = snapshot
            previous_conv_loss = check_loss

            if (
                eligible_for_stopping
                and stable_checks
                >= args.convergence_patience
            ):
                stop_reason = controller.reason if controller else "converged"
                should_stop = True

        if (
            convergence_enabled
            and step == args.steps
            and not should_stop
        ):
            stop_reason = "max_steps"

        if (
            args.checkpoint_every > 0
            and (
                step % args.checkpoint_every == 0
                or should_stop
                or step == args.steps
            )
        ):
            checkpoint_payload = {
                "checkpoint_version": 1,
                "patch_marker": PATCH_MARKER,
                "stage": args.stage,
                "seed": int(args.seed),
                "step": int(step),
                "stop_reason": (
                    stop_reason
                    if (
                        should_stop
                        or step == args.steps
                    )
                    else "running"
                ),
                "joint_state": _cpu_joint_state(
                    joint_state(
                        tau_raw,
                        drive_raw,
                        rbf_raw,
                    )
                ),
                "optimizer_state": (
                    optimizer.state_dict()
                ),
                "best_loss": float(best_loss),
                "best_adam_step": int(best_adam_step),
                "best_state": _cpu_joint_state(
                    best_state
                ),
                "stable_checks": int(
                    stable_checks
                ),
                "previous_conv_loss": (
                    None
                    if previous_conv_loss is None
                    else float(previous_conv_loss)
                ),
                "previous_conv_snapshot": (
                    previous_conv_snapshot
                ),
                "convergence_history": (
                    convergence_history
                ),
                "current_lrs": {
                    key: float(value)
                    for key, value
                    in current_lrs.items()
                },
                "torch_rng_state": (
                    torch.get_rng_state()
                ),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
                "numpy_random_state": (
                    np.random.get_state()
                ),
            }

            atomic_torch_save(
                checkpoint_payload,
                checkpoint_path,
            )

        if (
            step == 1
            or step % 100 == 0
            or step == args.steps
        ):
            raw_mse = float(
                torch.mean(
                    (
                        prediction
                        - target
                    ).square()
                ).item()
            )

            print(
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

        if should_stop:
            print()
            print(
                "D14 Adam early stop: "
                f"{stop_reason} "
                f"at step {step}."
            )
            break

    # Preserve the actual stable state if convergence selected the stop.
    # Adaptive and budget stops use the best training state before L-BFGS.
    if stop_reason == "converged":
        selected_adam_step = actual_adam_steps
    else:
        restore_joint_state(best_state, tau_raw, drive_raw, rbf_raw)
        selected_adam_step = best_adam_step
    project_joint_parameters(
        drive_raw,
        rbf_raw,
        diagonal,
    )

    if controller:
        print("Selected Adam step:", selected_adam_step)
    print(
        "Best Adam normalized loss:",
        best_loss,
    )
    print(
        "Actual Adam steps:",
        actual_adam_steps,
    )
    print(
        "Adam stop reason:",
        stop_reason,
    )

    # ========================================================
    # JOINT LBFGS POLISH
    # ========================================================

    if args.lbfgs_steps > 0:
        before_lbfgs = joint_state(
            tau_raw,
            drive_raw,
            rbf_raw,
        )

        with torch.no_grad():
            before_prediction, before_target = (
                predict_stage(
                    model,
                    train_sensory,
                    train_latent,
                    train_fmri,
                    kernels,
                    amplitude,
                    dt=dt,
                    tr=tr,
                    stage=args.stage,
                )
            )

            before_loss = float(
                normalized_mse(
                    before_prediction,
                    before_target,
                ).item()
            )

        lbfgs = torch.optim.LBFGS(
            [
                tau_raw,
                drive_raw,
                rbf_raw,
            ],
            lr=1.0,
            max_iter=args.lbfgs_steps,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad(
                set_to_none=True
            )

            prediction, target = predict_stage(
                model,
                train_sensory,
                train_latent,
                train_fmri,
                kernels,
                amplitude,
                dt=dt,
                tr=tr,
                stage=args.stage,
            )

            loss = normalized_mse(
                prediction,
                target,
            )
            loss.backward()
            return loss

        lbfgs.step(closure)

        project_joint_parameters(
            drive_raw,
            rbf_raw,
            diagonal,
        )

        with torch.no_grad():
            after_prediction, after_target = (
                predict_stage(
                    model,
                    train_sensory,
                    train_latent,
                    train_fmri,
                    kernels,
                    amplitude,
                    dt=dt,
                    tr=tr,
                    stage=args.stage,
                )
            )

            after_loss = float(
                normalized_mse(
                    after_prediction,
                    after_target,
                ).item()
            )

        if after_loss > before_loss:
            print(
                "LBFGS worsened loss; "
                "restoring selected Adam state."
            )
            restore_joint_state(
                before_lbfgs,
                tau_raw,
                drive_raw,
                rbf_raw,
            )
            project_joint_parameters(
                drive_raw,
                rbf_raw,
                diagonal,
            )
        else:
            print(
                "LBFGS accepted: "
                f"{before_loss:.6e} -> "
                f"{after_loss:.6e}"
            )

    # ========================================================
    # FINAL EVALUATION
    # ========================================================

    with torch.no_grad():
        train_prediction, train_target = (
            predict_stage(
                model,
                train_sensory,
                train_latent,
                train_fmri,
                kernels,
                amplitude,
                dt=dt,
                tr=tr,
                stage=args.stage,
            )
        )

        test_prediction, test_target = (
            predict_stage(
                model,
                test_sensory,
                test_latent,
                test_fmri,
                kernels,
                amplitude,
                dt=dt,
                tr=tr,
                stage=args.stage,
            )
        )

        train_mse = float(
            torch.mean(
                (
                    train_prediction
                    - train_target
                ).square()
            ).item()
        )

        test_mse = float(
            torch.mean(
                (
                    test_prediction
                    - test_target
                ).square()
            ).item()
        )

        learned_tau_np = (
            model
            .tau_values
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        learned_drive_np = (
            model
            .intrinsic_drive
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        learned_coeff_np = (
            model
            .explicit_rbf_coefficients
            .detach()
            .cpu()
            .numpy()
        )

    tau_metrics = asdict(
        compute_recovery_metrics(
            truth_tau_np,
            learned_tau_np,
        )
    )

    drive_metrics = asdict(
        compute_recovery_metrics(
            truth_drive_np,
            learned_drive_np,
        )
    )

    drive_metrics[
        "sign_accuracy"
    ] = float(
        np.mean(
            np.sign(truth_drive_np)
            == np.sign(learned_drive_np)
        )
    )

    drive_metrics[
        "max_abs_error"
    ] = float(
        np.max(
            np.abs(
                learned_drive_np
                - truth_drive_np
            )
        )
    )

    graph_metrics = d13_metrics(
        truth_coeff_np,
        learned_coeff_np,
        grid=eval_grid_np,
        centers=centers_np,
        sigma=sigma,
    )

    acceptance = None

    if benchmark_mode == "positive":
        acceptance = positive_acceptance(
            tau_metrics,
            drive_metrics,
            graph_metrics,
        )

        acceptance[
            "tau_checks"
        ] = _json_safe_checks(
            acceptance["tau_checks"]
        )
        acceptance[
            "drive_checks"
        ] = _json_safe_checks(
            acceptance["drive_checks"]
        )
        acceptance[
            "graph_checks"
        ] = _json_safe_checks(
            acceptance["graph_checks"]
        )

    print()
    print("=" * 90)
    print("D14 JOINT RESULT")
    print("=" * 90)
    print("Stage:", args.stage)
    print("Seed:", args.seed)
    print("Benchmark mode:", benchmark_mode)
    print("Train MSE:", train_mse)
    print("Test MSE:", test_mse)

    print()
    print("TAU RECOVERY")
    for key, value in tau_metrics.items():
        print(f"tau_{key}:", value)

    print()
    print("INTRINSIC-DRIVE RECOVERY")
    for key, value in drive_metrics.items():
        print(f"drive_{key}:", value)

    print()
    print("NONLINEAR-INTERACTION RECOVERY")
    for key, value in graph_metrics.items():
        print(f"graph_{key}:", value)

    if acceptance is not None:
        print()
        print("D14 POSITIVE ACCEPTANCE")
        print(
            "tau_pass:",
            acceptance["tau_pass"],
        )
        print(
            "drive_pass:",
            acceptance["drive_pass"],
        )
        print(
            "graph_pass:",
            acceptance["graph_pass"],
        )
        print(
            "global_pass:",
            acceptance["global_pass"],
        )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output
        / f"{prefix}_summary.json"
    )
    tau_path = (
        output
        / f"{prefix}_tau.npy"
    )
    drive_path = (
        output
        / f"{prefix}_drive.npy"
    )
    coeff_path = (
        output
        / f"{prefix}_coefficients.npy"
    )
    function_path = (
        output
        / f"{prefix}_functions.npz"
    )

    output_paths = [
        summary_path,
        tau_path,
        drive_path,
        coeff_path,
        function_path,
    ]

    if (
        not args.overwrite
        and any(
            path.exists()
            for path in output_paths
        )
    ):
        raise FileExistsError(
            "D14 output already exists. "
            "Use --overwrite."
        )

    np.save(
        tau_path,
        learned_tau_np,
    )
    np.save(
        drive_path,
        learned_drive_np,
    )
    np.save(
        coeff_path,
        learned_coeff_np,
    )

    truth_functions = functions_from_coefficients(
        truth_coeff_np,
        eval_grid_np,
        centers_np,
        sigma,
    )
    learned_functions = functions_from_coefficients(
        learned_coeff_np,
        eval_grid_np,
        centers_np,
        sigma,
    )

    np.savez_compressed(
        function_path,
        grid=eval_grid_np,
        truth_functions=truth_functions,
        learned_functions=learned_functions,
    )

    summary = {
        "patch_marker": PATCH_MARKER,
        "stage": args.stage,
        "seed": args.seed,
        "benchmark_mode": benchmark_mode,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "oracle_latent_max_abs_error": latent_error,
        "oracle_noiseless_fmri_max_abs_error": fmri_error,
        "optimizer_protocol": {
            "lr_schedule_patch_marker":
                LR_SCHEDULE_PATCH_MARKER,
            "adam_schedule":
                args.lr_schedule,
            "adam_steps":
                int(actual_adam_steps),
            "requested_max_adam_steps":
                int(args.steps),
            "minimum_adam_steps":
                (
                    None
                    if args.min_steps is None
                    else int(args.min_steps)
                ),
            "stop_reason":
                stop_reason,
            "best_adam_step": int(best_adam_step),
            "selected_adam_step": int(selected_adam_step),
            "adaptive_stop": args.adaptive_stop,
            "loss_target": args.loss_target,
            "anneal_step": controller.start if controller else None,
            "converged_step": (
                int(actual_adam_steps) if stop_reason == "converged" else None
            ),
            "convergence_grid": (
                [D14_CONV_GRID_MIN, D14_CONV_GRID_MAX, D14_CONV_GRID_POINTS]
                if convergence_enabled else None
            ),
            "convergence_enabled":
                bool(convergence_enabled),
            "convergence_check_every":
                (
                    int(args.convergence_check_every)
                    if convergence_enabled
                    else None
                ),
            "convergence_patience":
                (
                    int(args.convergence_patience)
                    if convergence_enabled
                    else None
                ),
            "convergence_thresholds":
                convergence_thresholds,
            "convergence_history":
                convergence_history,
            "checkpoint_every":
                int(args.checkpoint_every),
            "checkpoint_path":
                (
                    str(checkpoint_path)
                    if args.checkpoint_every > 0
                    else None
                ),
            "base_lr_tau":
                float(args.lr_tau),
            "base_lr_drive":
                float(args.lr_drive),
            "base_lr_rbf":
                float(args.lr_rbf),
            "piecewise_milestones":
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
            "lbfgs_steps":
                int(args.lbfgs_steps),
            "best_adam_normalized_loss":
                float(best_loss),
        },
        "tau_metrics": tau_metrics,
        "drive_metrics": drive_metrics,
        "graph_metrics": graph_metrics,
        "acceptance": acceptance,
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
