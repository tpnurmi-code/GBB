"""Patch GBB D14 steps 9-15.

Run this script from the GBB repository root:

    python patch_d14_steps_9_15.py

It creates/replaces:
    gbb/scripts/d14_joint_recovery.py

The generated runner implements:
- Step 9: exactly three trainable mechanism families
- Step 10: joint oracle parity
- Step 11: joint Adam optimization with separate learning rates
- Step 12: best joint checkpointing
- Step 13: joint LBFGS polish
- Step 14: tau/drive/function recovery metrics
- Step 15: pre-registered positive acceptance criteria

It does not modify the validated D13 runner.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys


PATCH_ID = "D14_STEPS_9_15_V1"
ROOT = Path.cwd()

D13_RUNNER = ROOT / "gbb" / "scripts" / "d13_gbb_rbf_connectivity.py"
D14_RUNNER = ROOT / "gbb" / "scripts" / "d14_joint_recovery.py"
CFC_PATH = ROOT / "gbb" / "models" / "cfc.py"
MESOCORT_PATH = ROOT / "gbb" / "models" / "mesocort_gbb.py"
RECOVERY_PATH = ROOT / "gbb" / "analysis" / "synthetic_recovery.py"
RBF_METRICS_PATH = ROOT / "gbb" / "analysis" / "d13_rbf_metrics.py"


def require_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run this patch from the GBB repository root."
        )
    return path.read_text(encoding="utf-8")


def require_fragment(text: str, fragment: str, *, where: Path) -> None:
    if fragment not in text:
        raise RuntimeError(
            f"Required prerequisite {fragment!r} was not found in {where}."
        )


def main() -> None:
    d13_text = require_file(D13_RUNNER)
    cfc_text = require_file(CFC_PATH)
    mesocort_text = require_file(MESOCORT_PATH)
    recovery_text = require_file(RECOVERY_PATH)
    rbf_metrics_text = require_file(RBF_METRICS_PATH)

    # Guard against patching a tree that has not completed the earlier
    # explicit-node-tau integration.
    for fragment in (
        "use_explicit_node_tau",
        "node_tau_raw",
        "def _tau_to_raw",
    ):
        require_fragment(
            cfc_text,
            fragment,
            where=CFC_PATH,
        )

    # The obsolete D8 guard conflicts with D14 explicit tau.
    if "D8 protected-drive anchoring currently" in cfc_text:
        raise RuntimeError(
            "The obsolete D8 fixed-tau guard is still present in "
            "gbb/models/cfc.py. Apply the previous D14 CFC guard patch "
            "first, rerun the tests, then run this patch."
        )

    # Verify the exact APIs this runner depends on.
    for fragment in (
        "def forward_explicit_rbf_sequence",
        "def tau_values",
        "def intrinsic_drive",
        "def explicit_rbf_coefficients",
    ):
        require_fragment(
            mesocort_text,
            fragment,
            where=MESOCORT_PATH,
        )

    require_fragment(
        recovery_text,
        "def compute_recovery_metrics",
        where=RECOVERY_PATH,
    )
    require_fragment(
        rbf_metrics_text,
        "def d13_metrics",
        where=RBF_METRICS_PATH,
    )
    require_fragment(
        rbf_metrics_text,
        "def functions_from_coefficients",
        where=RBF_METRICS_PATH,
    )

    # Sanity-check that this is the expected D13-generation of the tree.
    require_fragment(
        d13_text,
        "forward_explicit_rbf_sequence",
        where=D13_RUNNER,
    )
    require_fragment(
        d13_text,
        "normalized_mse",
        where=D13_RUNNER,
    )
    require_fragment(
        d13_text,
        "observe_exact",
        where=D13_RUNNER,
    )

    runner_source = '"""D14 joint recovery of tau, intrinsic drive, and nonlinear RBF interactions."""\n\nfrom __future__ import annotations\n\nimport argparse\nimport json\nfrom dataclasses import asdict\nfrom pathlib import Path\n\nimport numpy as np\nimport torch\n\nfrom gbb.analysis.d13_rbf_metrics import (\n    d13_metrics,\n    functions_from_coefficients,\n)\nfrom gbb.analysis.synthetic_recovery import (\n    compute_recovery_metrics,\n)\nfrom gbb.config import activate_config\nfrom gbb.scripts.d9_generator_matched_drive import (\n    load_runs,\n    normalized_mse,\n    observe_exact,\n    split_runs,\n    stack_runs,\n)\n\n\nPATCH_MARKER = "D14_STEPS_9_15_V1"\n\n\ndef parse_args():\n\n    parser = argparse.ArgumentParser()\n\n    parser.add_argument(\n        "--data",\n        type=Path,\n        required=True,\n    )\n\n    parser.add_argument(\n        "--config",\n        type=Path,\n        required=True,\n    )\n\n    parser.add_argument(\n        "--stage",\n        choices=[\n            "latent",\n            "noiseless_fmri",\n        ],\n        required=True,\n    )\n\n    parser.add_argument(\n        "--seed",\n        type=int,\n        required=True,\n    )\n\n    parser.add_argument(\n        "--split-seed",\n        type=int,\n        default=1,\n    )\n\n    parser.add_argument(\n        "--steps",\n        type=int,\n        default=2500,\n    )\n\n    parser.add_argument(\n        "--lr-tau",\n        type=float,\n        default=0.005,\n    )\n\n    parser.add_argument(\n        "--lr-drive",\n        type=float,\n        default=0.005,\n    )\n\n    parser.add_argument(\n        "--lr-rbf",\n        type=float,\n        default=0.01,\n    )\n\n    parser.add_argument(\n        "--lbfgs-steps",\n        type=int,\n        default=100,\n    )\n\n    parser.add_argument(\n        "--parity-tol",\n        type=float,\n        default=5e-7,\n    )\n\n    parser.add_argument(\n        "--device",\n        default="cuda",\n    )\n\n    parser.add_argument(\n        "--output",\n        type=Path,\n        required=True,\n    )\n\n    parser.add_argument(\n        "--overwrite",\n        action="store_true",\n    )\n\n    return parser.parse_args()\n\n\ndef predict_stage(\n    model,\n    sensory,\n    latent_truth,\n    fmri_truth,\n    kernels,\n    amplitude,\n    *,\n    dt,\n    tr,\n    stage,\n):\n\n    predicted_latent = (\n        model.forward_explicit_rbf_sequence(\n            sensory,\n            dt=dt,\n        )\n    )\n\n    if stage == "latent":\n        return (\n            predicted_latent,\n            latent_truth,\n        )\n\n    predicted_fmri = observe_exact(\n        predicted_latent,\n        kernels,\n        amplitude,\n        tr=tr,\n        dt=dt,\n        n_scans=fmri_truth.shape[1],\n    )\n\n    return (\n        predicted_fmri,\n        fmri_truth,\n    )\n\n\ndef joint_state(\n    tau_raw,\n    drive_raw,\n    rbf_raw,\n):\n    return {\n        "tau": tau_raw.detach().clone(),\n        "drive": drive_raw.detach().clone(),\n        "rbf": rbf_raw.detach().clone(),\n    }\n\n\ndef restore_joint_state(\n    state,\n    tau_raw,\n    drive_raw,\n    rbf_raw,\n) -> None:\n    with torch.no_grad():\n        tau_raw.copy_(state["tau"])\n        drive_raw.copy_(state["drive"])\n        rbf_raw.copy_(state["rbf"])\n\n\ndef project_joint_parameters(\n    drive_raw,\n    rbf_raw,\n    diagonal,\n) -> None:\n    """Apply only the pre-specified D14 parameter-domain safeguards."""\n\n    with torch.no_grad():\n        drive_raw.clamp_(\n            -2.0,\n            2.0,\n        )\n        rbf_raw.clamp_(\n            -0.5,\n            0.5,\n        )\n        rbf_raw[\n            diagonal,\n            diagonal,\n            :,\n        ] = 0.0\n\n\ndef positive_acceptance(\n    tau_metrics,\n    drive_metrics,\n    graph_metrics,\n):\n    """Pre-registered D14 positive matched-recovery criteria."""\n\n    tau_checks = {\n        "pearson_r>=0.95": (\n            tau_metrics["pearson_r"] >= 0.95\n        ),\n        "lin_ccc>=0.95": (\n            tau_metrics["lin_ccc"] >= 0.95\n        ),\n        "slope_in_[0.85,1.15]": (\n            0.85\n            <= tau_metrics["regression_slope"]\n            <= 1.15\n        ),\n        "mae<0.25_s": (\n            tau_metrics["mae"] < 0.25\n        ),\n    }\n\n    drive_checks = {\n        "pearson_r>=0.95": (\n            drive_metrics["pearson_r"] >= 0.95\n        ),\n        "lin_ccc>=0.95": (\n            drive_metrics["lin_ccc"] >= 0.95\n        ),\n        "slope_in_[0.85,1.15]": (\n            0.85\n            <= drive_metrics["regression_slope"]\n            <= 1.15\n        ),\n        "mae<0.04": (\n            drive_metrics["mae"] < 0.04\n        ),\n        "sign_accuracy==1": (\n            drive_metrics["sign_accuracy"] == 1.0\n        ),\n    }\n\n    graph_checks = {\n        "auroc>=0.99": (\n            graph_metrics["auroc"] >= 0.99\n        ),\n        "auprc>=0.95": (\n            graph_metrics["auprc"] >= 0.95\n        ),\n        "precision_at_k==1": (\n            graph_metrics["precision_at_k"] == 1.0\n        ),\n        "recall_at_k==1": (\n            graph_metrics["recall_at_k"] == 1.0\n        ),\n        "edge_function_r>=0.99": (\n            graph_metrics[\n                "edge_function_pearson_r"\n            ]\n            >= 0.99\n        ),\n        "edge_function_ccc>=0.98": (\n            graph_metrics[\n                "edge_function_ccc"\n            ]\n            >= 0.98\n        ),\n        "edge_function_rmse<0.002": (\n            graph_metrics[\n                "edge_function_rmse"\n            ]\n            < 2e-3\n        ),\n        "local_gain_r>=0.98": (\n            graph_metrics[\n                "local_gain_pearson_r"\n            ]\n            >= 0.98\n        ),\n        "local_gain_slope_in_[0.85,1.15]": (\n            0.85\n            <= graph_metrics[\n                "local_gain_slope"\n            ]\n            <= 1.15\n        ),\n        "orientation_sign_accuracy==1": (\n            graph_metrics[\n                "orientation_sign_accuracy"\n            ]\n            == 1.0\n        ),\n        "nonedge_function_rms<0.001": (\n            graph_metrics[\n                "nonedge_function_rms"\n            ]\n            < 1e-3\n        ),\n    }\n\n    tau_pass = all(\n        bool(value)\n        for value in tau_checks.values()\n    )\n    drive_pass = all(\n        bool(value)\n        for value in drive_checks.values()\n    )\n    graph_pass = all(\n        bool(value)\n        for value in graph_checks.values()\n    )\n\n    return {\n        "tau_checks": tau_checks,\n        "drive_checks": drive_checks,\n        "graph_checks": graph_checks,\n        "tau_pass": tau_pass,\n        "drive_pass": drive_pass,\n        "graph_pass": graph_pass,\n        "global_pass": (\n            tau_pass\n            and drive_pass\n            and graph_pass\n        ),\n    }\n\n\ndef _json_safe_checks(checks):\n    """Convert numpy/bool-like values to ordinary JSON booleans."""\n    return {\n        key: bool(value)\n        for key, value in checks.items()\n    }\n\n\ndef main() -> None:\n\n    args = parse_args()\n\n    data = (\n        args.data\n        .expanduser()\n        .resolve()\n    )\n\n    output = (\n        args.output\n        .expanduser()\n        .resolve()\n    )\n\n    torch.manual_seed(\n        args.seed\n    )\n    np.random.seed(\n        args.seed\n    )\n\n    if torch.cuda.is_available():\n        torch.cuda.manual_seed_all(\n            args.seed\n        )\n\n    activate_config(\n        args.config,\n        data_dir=data,\n    )\n\n    from gbb.config import config as c\n    from gbb.models.mesocort_gbb import (\n        MesocortGBB,\n    )\n\n    device = torch.device(\n        args.device\n    )\n\n    if (\n        device.type == "cuda"\n        and not torch.cuda.is_available()\n    ):\n        raise RuntimeError(\n            "CUDA requested but unavailable."\n        )\n\n    gt_path = (\n        data\n        / "ground_truth"\n        / "mechanistic_ground_truth.npz"\n    )\n\n    with np.load(\n        gt_path,\n        allow_pickle=False,\n    ) as gt:\n\n        truth_tau_np = np.asarray(\n            gt["tau_seconds"],\n            dtype=np.float64,\n        ).reshape(-1)\n\n        truth_drive_np = np.asarray(\n            gt["intrinsic_drive"],\n            dtype=np.float64,\n        ).reshape(-1)\n\n        truth_coeff_np = np.asarray(\n            gt[\n                "rbf_connectivity_coefficients"\n            ],\n            dtype=np.float64,\n        )\n\n        centers_np = np.asarray(\n            gt["rbf_centers"],\n            dtype=np.float64,\n        )\n\n        sigma = float(\n            np.asarray(\n                gt["rbf_sigma"]\n            ).reshape(-1)[0]\n        )\n\n        stimulus_gain_np = np.asarray(\n            gt["stimulus_gain"],\n            dtype=np.float64,\n        )\n\n        kernels_np = np.asarray(\n            gt["hrf_kernels"],\n            dtype=np.float64,\n        )\n\n        amplitude_np = np.asarray(\n            gt["hrf_amplitude"],\n            dtype=np.float64,\n        ).reshape(-1)\n\n    n_nodes = int(\n        truth_coeff_np.shape[0]\n    )\n\n    if truth_tau_np.shape != (n_nodes,):\n        raise RuntimeError(\n            "D14 tau truth shape mismatch: "\n            f"{truth_tau_np.shape}"\n        )\n\n    if truth_drive_np.shape != (n_nodes,):\n        raise RuntimeError(\n            "D14 drive truth shape mismatch: "\n            f"{truth_drive_np.shape}"\n        )\n\n    manifest = json.loads(\n        (\n            data\n            / "ground_truth"\n            / "ground_truth_manifest.json"\n        ).read_text(\n            encoding="utf-8"\n        )\n    )\n\n    generator_config = manifest["config"]\n\n    if not bool(\n        generator_config.get(\n            "d14_joint",\n            False,\n        )\n    ):\n        raise RuntimeError(\n            "Dataset is not a D14 joint benchmark."\n        )\n\n    benchmark_mode = str(\n        generator_config.get(\n            "mode",\n            "positive",\n        )\n    )\n\n    dt = float(\n        generator_config["neural_dt"]\n    )\n    tr = float(\n        generator_config["tr"]\n    )\n\n    eval_grid_np = np.linspace(\n        float(\n            generator_config[\n                "function_eval_min"\n            ]\n        ),\n        float(\n            generator_config[\n                "function_eval_max"\n            ]\n        ),\n        221,\n        dtype=np.float64,\n    )\n\n    required = {\n        "explicit RBF": (\n            c.GRAPH_MODE\n            == "explicit_rbf"\n        ),\n        "graph_mix=1": (\n            abs(\n                float(c.GRAPH_MIX)\n                - 1.0\n            )\n            < 1e-12\n        ),\n        "fixed gate": bool(\n            c.CFC_FIX_GATE_TO_ONE\n        ),\n        "tau not fixed": not bool(\n            c.CFC_FIX_TAU_TO_CONSTANT\n        ),\n        "explicit node tau": bool(\n            c.CFC_USE_EXPLICIT_NODE_TAU\n        ),\n        "no node bias": bool(\n            c.CFC_DISABLE_NODE_BIAS\n        ),\n        "explicit drive": bool(\n            c.CFC_USE_EXPLICIT_NODE_DRIVE\n        ),\n        "drive not fixed": not bool(\n            c.CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT\n        ),\n        "protected state": bool(\n            c.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION\n        ),\n        "zero h0": not bool(\n            c.CFC_INITIAL_HIDDEN_FROM_CONTEXT\n        ),\n        "no context drive": not bool(\n            c.CFC_USE_EXTRACTOR_CONTEXT_IN_DRIVE\n        ),\n        "no fMRI step": not bool(\n            c.CFC_USE_FMRI_STEP_INPUT\n        ),\n        "no residual": not bool(\n            c.CFC_RESIDUAL_PREDICTION_FROM_LAST_FMRI\n        ),\n        "two-channel CfC": (\n            int(c.CFC_BACKBONE_UNITS)\n            == 2\n        ),\n        "basis count": (\n            int(c.EXPLICIT_RBF_NUM_BASIS)\n            == truth_coeff_np.shape[2]\n        ),\n        "sigma": (\n            abs(\n                float(c.EXPLICIT_RBF_SIGMA)\n                - sigma\n            )\n            < 1e-12\n        ),\n    }\n\n    failed = [\n        key\n        for key, passed\n        in required.items()\n        if not passed\n    ]\n\n    if failed:\n        raise RuntimeError(\n            "D14 configuration preflight "\n            f"failed: {failed}"\n        )\n\n    print()\n    print(\n        "D14 CONFIGURATION PREFLIGHT: PASS"\n    )\n    print(\n        "Benchmark mode:",\n        benchmark_mode,\n    )\n\n    runs = load_runs(\n        data,\n        n_nodes=n_nodes,\n        sensory_mask=np.ones(\n            n_nodes,\n            dtype=np.float64,\n        ),\n        stimulus_gain=stimulus_gain_np,\n        device=device,\n    )\n\n    train_runs, test_runs = split_runs(\n        runs,\n        args.split_seed,\n    )\n\n    (\n        train_latent,\n        train_sensory,\n        train_fmri,\n        _,\n    ) = stack_runs(train_runs)\n\n    (\n        test_latent,\n        test_sensory,\n        test_fmri,\n        _,\n    ) = stack_runs(test_runs)\n\n    (\n        all_latent,\n        all_sensory,\n        all_fmri,\n        _,\n    ) = stack_runs(runs)\n\n    model = MesocortGBB(\n        num_nodes=n_nodes,\n        time_points=int(\n            train_latent.shape[1]\n        ),\n        freeze_extractor=True,\n        sensory_mask=torch.ones(\n            n_nodes,\n            1,\n        ),\n        model_type=c.MODEL_TYPE,\n        hidden_dim=int(\n            c.FEAT_EXT_HIDDEN\n        ),\n        use_hemodynamic_head=False,\n        allow_all_nodes=True,\n    )\n\n    model = model.to(\n        device=device,\n        dtype=torch.float64,\n    )\n    model.eval()\n\n    for parameter in model.parameters():\n        parameter.requires_grad_(False)\n\n    if model.explicit_rbf_graph is None:\n        raise RuntimeError(\n            "Explicit RBF graph missing."\n        )\n\n    tau_raw = model.cfc.node_tau_raw\n    drive_raw = model.cfc.node_drive_raw\n    rbf_raw = (\n        model\n        .explicit_rbf_graph\n        .raw_coeff\n    )\n\n    if tau_raw is None:\n        raise RuntimeError(\n            "D14 node_tau_raw missing."\n        )\n\n    if drive_raw is None:\n        raise RuntimeError(\n            "D14 node_drive_raw missing."\n        )\n\n    tau_raw.requires_grad_(True)\n    drive_raw.requires_grad_(True)\n    rbf_raw.requires_grad_(True)\n\n    trainable = [\n        name\n        for name, parameter\n        in model.named_parameters()\n        if parameter.requires_grad\n    ]\n\n    expected_trainable = [\n        "cfc.node_drive_raw",\n        "cfc.node_tau_raw",\n        "explicit_rbf_graph.raw_coeff",\n    ]\n\n    print(\n        "Trainable parameters:",\n        trainable,\n    )\n\n    if sorted(trainable) != sorted(\n        expected_trainable\n    ):\n        raise RuntimeError(\n            "Unexpected D14 trainable parameters: "\n            f"{trainable}"\n        )\n\n    truth_tau = torch.as_tensor(\n        truth_tau_np,\n        dtype=torch.float64,\n        device=device,\n    )\n    truth_drive = torch.as_tensor(\n        truth_drive_np,\n        dtype=torch.float64,\n        device=device,\n    )\n    truth_coeff = torch.as_tensor(\n        truth_coeff_np,\n        dtype=torch.float64,\n        device=device,\n    )\n    kernels = torch.as_tensor(\n        kernels_np,\n        dtype=torch.float64,\n        device=device,\n    )\n    amplitude = torch.as_tensor(\n        amplitude_np,\n        dtype=torch.float64,\n        device=device,\n    )\n\n    # ========================================================\n    # D14-0 JOINT ORACLE PARITY\n    # ========================================================\n\n    initial_state = joint_state(\n        tau_raw,\n        drive_raw,\n        rbf_raw,\n    )\n\n    if torch.any(\n        truth_drive <= -1.0\n    ) or torch.any(\n        truth_drive >= 1.0\n    ):\n        raise RuntimeError(\n            "D14 intrinsic-drive truth must lie "\n            "strictly inside (-1, 1)."\n        )\n\n    with torch.no_grad():\n        tau_raw.copy_(\n            model.cfc._tau_to_raw(\n                truth_tau\n            )\n        )\n        drive_raw.copy_(\n            torch.atanh(\n                truth_drive\n            )\n        )\n        rbf_raw.copy_(\n            truth_coeff\n        )\n\n        oracle_latent = (\n            model.forward_explicit_rbf_sequence(\n                all_sensory,\n                dt=dt,\n            )\n        )\n\n        oracle_fmri = observe_exact(\n            oracle_latent,\n            kernels,\n            amplitude,\n            tr=tr,\n            dt=dt,\n            n_scans=all_fmri.shape[1],\n        )\n\n        latent_error = float(\n            torch.max(\n                torch.abs(\n                    oracle_latent\n                    - all_latent\n                )\n            ).item()\n        )\n\n        fmri_error = float(\n            torch.max(\n                torch.abs(\n                    oracle_fmri\n                    - all_fmri\n                )\n            ).item()\n        )\n\n    restore_joint_state(\n        initial_state,\n        tau_raw,\n        drive_raw,\n        rbf_raw,\n    )\n\n    print()\n    print(\n        "D14-0 JOINT ORACLE PARITY"\n    )\n    print(\n        "Oracle latent max abs error:",\n        latent_error,\n    )\n    print(\n        "Oracle noiseless-fMRI max abs error:",\n        fmri_error,\n    )\n\n    if (\n        latent_error > args.parity_tol\n        or fmri_error > args.parity_tol\n    ):\n        raise RuntimeError(\n            "D14-0 joint parity FAILED."\n        )\n\n    print(\n        "D14-0 joint generator parity: PASS"\n    )\n\n    # ========================================================\n    # JOINT ADAM\n    # ========================================================\n\n    optimizer = torch.optim.Adam(\n        [\n            {\n                "params": [tau_raw],\n                "lr": args.lr_tau,\n                "weight_decay": 0.0,\n            },\n            {\n                "params": [drive_raw],\n                "lr": args.lr_drive,\n                "weight_decay": 0.0,\n            },\n            {\n                "params": [rbf_raw],\n                "lr": args.lr_rbf,\n                "weight_decay": 0.0,\n            },\n        ]\n    )\n\n    best_loss = float("inf")\n    best_state = joint_state(\n        tau_raw,\n        drive_raw,\n        rbf_raw,\n    )\n\n    diagonal = torch.arange(\n        n_nodes,\n        device=device,\n    )\n\n    for step in range(\n        1,\n        args.steps + 1,\n    ):\n        optimizer.zero_grad(\n            set_to_none=True\n        )\n\n        prediction, target = predict_stage(\n            model,\n            train_sensory,\n            train_latent,\n            train_fmri,\n            kernels,\n            amplitude,\n            dt=dt,\n            tr=tr,\n            stage=args.stage,\n        )\n\n        loss = normalized_mse(\n            prediction,\n            target,\n        )\n\n        current_loss = float(\n            loss.item()\n        )\n\n        # Store the state that actually produced current_loss.\n        if current_loss < best_loss:\n            best_loss = current_loss\n            best_state = joint_state(\n                tau_raw,\n                drive_raw,\n                rbf_raw,\n            )\n\n        loss.backward()\n        optimizer.step()\n\n        project_joint_parameters(\n            drive_raw,\n            rbf_raw,\n            diagonal,\n        )\n\n        if (\n            step == 1\n            or step % 100 == 0\n            or step == args.steps\n        ):\n            raw_mse = float(\n                torch.mean(\n                    (\n                        prediction\n                        - target\n                    ).square()\n                ).item()\n            )\n\n            print(\n                f"Adam {step:4d}/"\n                f"{args.steps} "\n                f"normalized_loss="\n                f"{current_loss:.6e} "\n                f"raw_mse="\n                f"{raw_mse:.6e}"\n            )\n\n    restore_joint_state(\n        best_state,\n        tau_raw,\n        drive_raw,\n        rbf_raw,\n    )\n    project_joint_parameters(\n        drive_raw,\n        rbf_raw,\n        diagonal,\n    )\n\n    print(\n        "Best Adam normalized loss:",\n        best_loss,\n    )\n\n    # ========================================================\n    # JOINT LBFGS POLISH\n    # ========================================================\n\n    if args.lbfgs_steps > 0:\n        before_lbfgs = joint_state(\n            tau_raw,\n            drive_raw,\n            rbf_raw,\n        )\n\n        with torch.no_grad():\n            before_prediction, before_target = (\n                predict_stage(\n                    model,\n                    train_sensory,\n                    train_latent,\n                    train_fmri,\n                    kernels,\n                    amplitude,\n                    dt=dt,\n                    tr=tr,\n                    stage=args.stage,\n                )\n            )\n\n            before_loss = float(\n                normalized_mse(\n                    before_prediction,\n                    before_target,\n                ).item()\n            )\n\n        lbfgs = torch.optim.LBFGS(\n            [\n                tau_raw,\n                drive_raw,\n                rbf_raw,\n            ],\n            lr=1.0,\n            max_iter=args.lbfgs_steps,\n            line_search_fn="strong_wolfe",\n        )\n\n        def closure():\n            lbfgs.zero_grad(\n                set_to_none=True\n            )\n\n            prediction, target = predict_stage(\n                model,\n                train_sensory,\n                train_latent,\n                train_fmri,\n                kernels,\n                amplitude,\n                dt=dt,\n                tr=tr,\n                stage=args.stage,\n            )\n\n            loss = normalized_mse(\n                prediction,\n                target,\n            )\n            loss.backward()\n            return loss\n\n        lbfgs.step(closure)\n\n        project_joint_parameters(\n            drive_raw,\n            rbf_raw,\n            diagonal,\n        )\n\n        with torch.no_grad():\n            after_prediction, after_target = (\n                predict_stage(\n                    model,\n                    train_sensory,\n                    train_latent,\n                    train_fmri,\n                    kernels,\n                    amplitude,\n                    dt=dt,\n                    tr=tr,\n                    stage=args.stage,\n                )\n            )\n\n            after_loss = float(\n                normalized_mse(\n                    after_prediction,\n                    after_target,\n                ).item()\n            )\n\n        if after_loss > before_loss:\n            print(\n                "LBFGS worsened loss; "\n                "restoring best Adam state."\n            )\n            restore_joint_state(\n                before_lbfgs,\n                tau_raw,\n                drive_raw,\n                rbf_raw,\n            )\n            project_joint_parameters(\n                drive_raw,\n                rbf_raw,\n                diagonal,\n            )\n        else:\n            print(\n                "LBFGS accepted: "\n                f"{before_loss:.6e} -> "\n                f"{after_loss:.6e}"\n            )\n\n    # ========================================================\n    # FINAL EVALUATION\n    # ========================================================\n\n    with torch.no_grad():\n        train_prediction, train_target = (\n            predict_stage(\n                model,\n                train_sensory,\n                train_latent,\n                train_fmri,\n                kernels,\n                amplitude,\n                dt=dt,\n                tr=tr,\n                stage=args.stage,\n            )\n        )\n\n        test_prediction, test_target = (\n            predict_stage(\n                model,\n                test_sensory,\n                test_latent,\n                test_fmri,\n                kernels,\n                amplitude,\n                dt=dt,\n                tr=tr,\n                stage=args.stage,\n            )\n        )\n\n        train_mse = float(\n            torch.mean(\n                (\n                    train_prediction\n                    - train_target\n                ).square()\n            ).item()\n        )\n\n        test_mse = float(\n            torch.mean(\n                (\n                    test_prediction\n                    - test_target\n                ).square()\n            ).item()\n        )\n\n        learned_tau_np = (\n            model\n            .tau_values\n            .detach()\n            .cpu()\n            .numpy()\n            .reshape(-1)\n        )\n\n        learned_drive_np = (\n            model\n            .intrinsic_drive\n            .detach()\n            .cpu()\n            .numpy()\n            .reshape(-1)\n        )\n\n        learned_coeff_np = (\n            model\n            .explicit_rbf_coefficients\n            .detach()\n            .cpu()\n            .numpy()\n        )\n\n    tau_metrics = asdict(\n        compute_recovery_metrics(\n            truth_tau_np,\n            learned_tau_np,\n        )\n    )\n\n    drive_metrics = asdict(\n        compute_recovery_metrics(\n            truth_drive_np,\n            learned_drive_np,\n        )\n    )\n\n    drive_metrics[\n        "sign_accuracy"\n    ] = float(\n        np.mean(\n            np.sign(truth_drive_np)\n            == np.sign(learned_drive_np)\n        )\n    )\n\n    drive_metrics[\n        "max_abs_error"\n    ] = float(\n        np.max(\n            np.abs(\n                learned_drive_np\n                - truth_drive_np\n            )\n        )\n    )\n\n    graph_metrics = d13_metrics(\n        truth_coeff_np,\n        learned_coeff_np,\n        grid=eval_grid_np,\n        centers=centers_np,\n        sigma=sigma,\n    )\n\n    acceptance = None\n\n    if benchmark_mode == "positive":\n        acceptance = positive_acceptance(\n            tau_metrics,\n            drive_metrics,\n            graph_metrics,\n        )\n\n        acceptance[\n            "tau_checks"\n        ] = _json_safe_checks(\n            acceptance["tau_checks"]\n        )\n        acceptance[\n            "drive_checks"\n        ] = _json_safe_checks(\n            acceptance["drive_checks"]\n        )\n        acceptance[\n            "graph_checks"\n        ] = _json_safe_checks(\n            acceptance["graph_checks"]\n        )\n\n    print()\n    print("=" * 90)\n    print("D14 JOINT RESULT")\n    print("=" * 90)\n    print("Stage:", args.stage)\n    print("Seed:", args.seed)\n    print("Benchmark mode:", benchmark_mode)\n    print("Train MSE:", train_mse)\n    print("Test MSE:", test_mse)\n\n    print()\n    print("TAU RECOVERY")\n    for key, value in tau_metrics.items():\n        print(f"tau_{key}:", value)\n\n    print()\n    print("INTRINSIC-DRIVE RECOVERY")\n    for key, value in drive_metrics.items():\n        print(f"drive_{key}:", value)\n\n    print()\n    print("NONLINEAR-INTERACTION RECOVERY")\n    for key, value in graph_metrics.items():\n        print(f"graph_{key}:", value)\n\n    if acceptance is not None:\n        print()\n        print("D14 POSITIVE ACCEPTANCE")\n        print(\n            "tau_pass:",\n            acceptance["tau_pass"],\n        )\n        print(\n            "drive_pass:",\n            acceptance["drive_pass"],\n        )\n        print(\n            "graph_pass:",\n            acceptance["graph_pass"],\n        )\n        print(\n            "global_pass:",\n            acceptance["global_pass"],\n        )\n\n    output.mkdir(\n        parents=True,\n        exist_ok=True,\n    )\n\n    prefix = (\n        f"D14_{args.stage}_"\n        f"seed{args.seed:02d}"\n    )\n\n    summary_path = (\n        output\n        / f"{prefix}_summary.json"\n    )\n    tau_path = (\n        output\n        / f"{prefix}_tau.npy"\n    )\n    drive_path = (\n        output\n        / f"{prefix}_drive.npy"\n    )\n    coeff_path = (\n        output\n        / f"{prefix}_coefficients.npy"\n    )\n    function_path = (\n        output\n        / f"{prefix}_functions.npz"\n    )\n\n    output_paths = [\n        summary_path,\n        tau_path,\n        drive_path,\n        coeff_path,\n        function_path,\n    ]\n\n    if (\n        not args.overwrite\n        and any(\n            path.exists()\n            for path in output_paths\n        )\n    ):\n        raise FileExistsError(\n            "D14 output already exists. "\n            "Use --overwrite."\n        )\n\n    np.save(\n        tau_path,\n        learned_tau_np,\n    )\n    np.save(\n        drive_path,\n        learned_drive_np,\n    )\n    np.save(\n        coeff_path,\n        learned_coeff_np,\n    )\n\n    truth_functions = functions_from_coefficients(\n        truth_coeff_np,\n        eval_grid_np,\n        centers_np,\n        sigma,\n    )\n    learned_functions = functions_from_coefficients(\n        learned_coeff_np,\n        eval_grid_np,\n        centers_np,\n        sigma,\n    )\n\n    np.savez_compressed(\n        function_path,\n        grid=eval_grid_np,\n        truth_functions=truth_functions,\n        learned_functions=learned_functions,\n    )\n\n    summary = {\n        "patch_marker": PATCH_MARKER,\n        "stage": args.stage,\n        "seed": args.seed,\n        "benchmark_mode": benchmark_mode,\n        "train_mse": train_mse,\n        "test_mse": test_mse,\n        "oracle_latent_max_abs_error": latent_error,\n        "oracle_noiseless_fmri_max_abs_error": fmri_error,\n        "tau_metrics": tau_metrics,\n        "drive_metrics": drive_metrics,\n        "graph_metrics": graph_metrics,\n        "acceptance": acceptance,\n    }\n\n    summary_path.write_text(\n        json.dumps(\n            summary,\n            indent=2,\n        )\n        + "\\n",\n        encoding="utf-8",\n    )\n\n    print()\n    print("Saved:", summary_path)\n\n\nif __name__ == "__main__":\n    main()\n'

    # Syntax-check before touching the repository.
    compile(
        runner_source,
        str(D14_RUNNER),
        "exec",
    )

    D14_RUNNER.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if D14_RUNNER.exists():
        existing = D14_RUNNER.read_text(
            encoding="utf-8"
        )

        if existing == runner_source:
            print(
                "D14 steps 9-15 are already patched; no changes required."
            )
            return

        backup = D14_RUNNER.with_name(
            "d14_joint_recovery.py.before_steps_9_15"
        )

        if not backup.exists():
            shutil.copy2(
                D14_RUNNER,
                backup,
            )
            print(
                "Backup created:",
                backup,
            )
        else:
            print(
                "Existing backup preserved:",
                backup,
            )

    D14_RUNNER.write_text(
        runner_source,
        encoding="utf-8",
        newline="\n",
    )

    # Verify exactly what was written.
    written = D14_RUNNER.read_text(
        encoding="utf-8"
    )

    if "D14_STEPS_9_15_V1" not in written:
        raise RuntimeError(
            "Patch marker missing after write."
        )

    required_written_fragments = (
        'expected_trainable = [',
        '"cfc.node_drive_raw"',
        '"cfc.node_tau_raw"',
        '"explicit_rbf_graph.raw_coeff"',
        "D14-0 JOINT ORACLE PARITY",
        "--lr-tau",
        "--lr-drive",
        "--lr-rbf",
        "positive_acceptance",
        '"global_pass"',
        "compute_recovery_metrics",
        "d13_metrics",
    )

    for fragment in required_written_fragments:
        if fragment not in written:
            raise RuntimeError(
                f"Generated D14 runner is missing {fragment!r}."
            )

    compile(
        written,
        str(D14_RUNNER),
        "exec",
    )

    print()
    print("Patched:", D14_RUNNER)
    print("Patch ID:", PATCH_ID)
    print()
    print("D14 steps 9-15 patch: PASS")
    print()
    print("Next validation commands:")
    print("  python -m py_compile gbb/scripts/d14_joint_recovery.py")
    print("  python -m pytest -q")
    print("  git diff --check")
    print()
    print(
        "Do not start D14 training unless the full test suite is clean "
        "and D14-0 oracle parity passes."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("D14 steps 9-15 patch: FAILED")
        print(type(exc).__name__ + ":", exc)
        sys.exit(1)
