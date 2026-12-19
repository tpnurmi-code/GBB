"""D12c explicit-linear connectivity recovery inside MesocortGBB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gbb.config import activate_config
from gbb.scripts.d9_generator_matched_drive import (
    load_runs,
    normalized_mse,
    observe_exact,
    split_runs,
    stack_runs,
)
from gbb.scripts.d12_generator_matched_connectivity import (
    connectivity_metrics,
)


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
        default=800,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=40,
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

    return parser.parse_args()


def predict_stage(
    model,
    sensory,
    target_latent,
    target_fmri,
    kernels,
    amplitude,
    *,
    dt,
    tr,
    stage,
):

    predicted_latent = (
        model.forward_explicit_linear_sequence(
            sensory,
            dt=dt,
        )
    )

    if stage == "latent":
        return (
            predicted_latent,
            target_latent,
        )

    predicted_fmri = observe_exact(
        predicted_latent,
        kernels,
        amplitude,
        tr=tr,
        dt=dt,
        n_scans=target_fmri.shape[1],
    )

    return (
        predicted_fmri,
        target_fmri,
    )


def main() -> None:

    args = parse_args()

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
        f"D12c_{args.stage}_"
        f"seed{args.seed:02d}"
    )

    summary_path = (
        output
        / f"{prefix}_summary.json"
    )

    matrix_path = (
        output
        / f"{prefix}_connectivity.npy"
    )

    if (
        not args.overwrite
        and (
            summary_path.exists()
            or matrix_path.exists()
        )
    ):
        raise FileExistsError(
            "D12c output already exists. "
            "Use --overwrite to replace it."
        )

    torch.manual_seed(
        args.seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed
        )

    np.random.seed(
        args.seed
    )

    activate_config(
        args.config,
        data_dir=data,
    )

    # Import after activation so the flat compatibility
    # configuration reflects the D12c TOML.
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

        truth_w_np = np.asarray(
            gt[
                "linear_connectivity"
            ],
            dtype=np.float64,
        )

        tau_np = np.asarray(
            gt[
                "tau_seconds"
            ],
            dtype=np.float64,
        ).reshape(-1)

        drive_np = np.asarray(
            gt[
                "intrinsic_drive"
            ],
            dtype=np.float64,
        ).reshape(-1)

        kernels_np = np.asarray(
            gt[
                "hrf_kernels"
            ],
            dtype=np.float64,
        )

        amplitude_np = np.asarray(
            gt[
                "hrf_amplitude"
            ],
            dtype=np.float64,
        ).reshape(-1)

        stimulus_gain_np = np.asarray(
            gt[
                "stimulus_gain"
            ],
            dtype=np.float64,
        ).reshape(-1)

    n_nodes = int(
        truth_w_np.shape[0]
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

    generator_config = (
        manifest[
            "config"
        ]
    )

    if not bool(
        generator_config.get(
            "d12c_gbb_core",
            False,
        )
    ):
        raise RuntimeError(
            "Dataset is not marked as D12c."
        )

    if (
        generator_config.get(
            "neural_integration"
        )
        != "cfc_exponential"
    ):
        raise RuntimeError(
            "D12c requires "
            "cfc_exponential generator dynamics."
        )

    dt = float(
        generator_config[
            "neural_dt"
        ]
    )

    tr = float(
        generator_config[
            "tr"
        ]
    )

    if not np.allclose(
        tau_np,
        float(
            c.CFC_FIXED_TAU_VALUE
        ),
        atol=1e-12,
    ):
        raise RuntimeError(
            "Generator tau does not match "
            "the fixed model tau."
        )

    if not np.allclose(
        drive_np,
        0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "D12c requires intrinsic drive = 0."
        )

    required = {
        "explicit graph":
            c.GRAPH_MODE
            == "explicit_linear",

        "graph_mix=1":
            abs(
                float(
                    c.GRAPH_MIX
                )
                - 1.0
            )
            < 1e-12,

        "fixed gate":
            bool(
                c.CFC_FIX_GATE_TO_ONE
            ),

        "fixed tau":
            bool(
                c.CFC_FIX_TAU_TO_CONSTANT
            ),

        "node bias disabled":
            bool(
                c.CFC_DISABLE_NODE_BIAS
            ),

        "explicit drive":
            bool(
                c.CFC_USE_EXPLICIT_NODE_DRIVE
            ),

        "fixed drive":
            bool(
                c.CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT
            ),

        "drive zero":
            abs(
                float(
                    c.CFC_FIXED_INTRINSIC_DRIVE_VALUE
                )
            )
            < 1e-12,

        "protected channel":
            bool(
                c.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION
            ),

        "zero h0":
            not bool(
                c.CFC_INITIAL_HIDDEN_FROM_CONTEXT
            ),

        "no context drive":
            not bool(
                c.CFC_USE_EXTRACTOR_CONTEXT_IN_DRIVE
            ),

        "no fMRI step input":
            not bool(
                c.CFC_USE_FMRI_STEP_INPUT
            ),

        "no residual prediction":
            not bool(
                c.CFC_RESIDUAL_PREDICTION_FROM_LAST_FMRI
            ),

        "two-channel CfC":
            int(
                c.CFC_BACKBONE_UNITS
            )
            == 2,
    }

    failed = [
        name
        for name, passed
        in required.items()
        if not passed
    ]

    if failed:
        raise RuntimeError(
            "D12c configuration preflight "
            f"failed: {failed}"
        )

    print()
    print(
        "D12c CONFIGURATION PREFLIGHT: PASS"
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

    (
        train_runs,
        test_runs,
    ) = split_runs(
        runs,
        args.split_seed,
    )

    (
        train_latent,
        train_sensory,
        train_fmri,
        _,
    ) = stack_runs(
        train_runs
    )

    (
        test_latent,
        test_sensory,
        test_fmri,
        _,
    ) = stack_runs(
        test_runs
    )

    (
        all_latent,
        all_sensory,
        all_fmri,
        _,
    ) = stack_runs(
        runs
    )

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

    # D12c isolation:
    # freeze everything and then explicitly
    # unfreeze only W.
    for parameter in model.parameters():
        parameter.requires_grad_(
            False
        )

    if (
        model.explicit_linear_graph
        is None
    ):
        raise RuntimeError(
            "Explicit linear graph missing."
        )

    raw_w = (
        model
        .explicit_linear_graph
        .raw_weight
    )

    raw_w.requires_grad_(
        True
    )

    trainable = [
        name
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    ]

    print(
        "Trainable parameters:",
        trainable,
    )

    if trainable != [
        "explicit_linear_graph.raw_weight"
    ]:
        raise RuntimeError(
            "Unexpected D12c trainable "
            f"parameters: {trainable}"
        )

    truth_w = torch.as_tensor(
        truth_w_np,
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
    # D12c-0: oracle parity INSIDE MesocortGBB
    # ========================================================

    initial_w = (
        raw_w
        .detach()
        .clone()
    )

    with torch.no_grad():

        raw_w.copy_(
            truth_w
        )

        oracle_latent = (
            model.forward_explicit_linear_sequence(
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

        raw_w.copy_(
            initial_w
        )

    print()
    print("D12c-0 ORACLE PARITY")
    print(
        "Oracle latent max abs error:",
        latent_error,
    )
    print(
        "Oracle noiseless-fMRI max abs error:",
        fmri_error,
    )

    if (
        latent_error
        > args.parity_tol
        or fmri_error
        > args.parity_tol
    ):
        raise RuntimeError(
            "D12c-0 parity FAILED. "
            "Do not interpret connectivity "
            "recovery."
        )

    print(
        "D12c-0 generator parity: PASS"
    )

    # ========================================================
    # Optimize ONLY W
    # ========================================================

    optimizer = torch.optim.Adam(
        [
            raw_w
        ],
        lr=args.lr,
    )

    for step in range(
        1,
        args.steps + 1,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction, target = (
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

        loss = normalized_mse(
            prediction,
            target,
        )

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            raw_w.clamp_(
                -0.5,
                0.5,
            )
            raw_w.fill_diagonal_(
                0.0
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
                f"Adam "
                f"{step:4d}/"
                f"{args.steps} "
                f"normalized_loss="
                f"{float(loss.item()):.6e} "
                f"raw_mse="
                f"{raw_mse:.6e}"
            )

    if args.lbfgs_steps > 0:

        lbfgs = torch.optim.LBFGS(
            [
                raw_w
            ],
            lr=1.0,
            max_iter=args.lbfgs_steps,
            line_search_fn="strong_wolfe",
        )

        def closure():

            lbfgs.zero_grad(
                set_to_none=True
            )

            prediction, target = (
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

            loss = normalized_mse(
                prediction,
                target,
            )

            loss.backward()

            return loss

        lbfgs.step(
            closure
        )

        with torch.no_grad():
            raw_w.clamp_(
                -0.5,
                0.5,
            )
            raw_w.fill_diagonal_(
                0.0
            )

    # ========================================================
    # Final evaluation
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

        learned_w = (
            model
            .explicit_connectivity
            .detach()
            .cpu()
            .numpy()
        )

    metrics = connectivity_metrics(
        truth_w_np,
        learned_w,
    )

    print()
    print("=" * 90)
    print("D12c RESULT")
    print("=" * 90)
    print("Stage:", args.stage)
    print("Seed:", args.seed)
    print("Train MSE:", train_mse)
    print("Test MSE:", test_mse)

    for key, value in metrics.items():
        print(
            f"{key}:",
            value,
        )

    print()
    print("Learned W:")
    print(learned_w)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        matrix_path,
        learned_w,
    )

    summary = {
        "stage":
            args.stage,
        "seed":
            args.seed,
        "train_mse":
            train_mse,
        "test_mse":
            test_mse,
        "oracle_latent_max_abs_error":
            latent_error,
        "oracle_noiseless_fmri_max_abs_error":
            fmri_error,
        "metrics":
            metrics,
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
    print(
        "Saved:",
        summary_path,
    )


if __name__ == "__main__":
    main()