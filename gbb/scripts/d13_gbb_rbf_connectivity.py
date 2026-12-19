"""D13 nonlinear RBF connectivity recovery inside MesocortGBB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gbb.analysis.d13_rbf_metrics import (
    d13_metrics,
)
from gbb.config import activate_config
from gbb.scripts.d9_generator_matched_drive import (
    load_runs,
    normalized_mse,
    observe_exact,
    split_runs,
    stack_runs,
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
        default=1200,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=50,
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

    predicted_fmri = (
        observe_exact(
            predicted_latent,
            kernels,
            amplitude,
            tr=tr,
            dt=dt,
            n_scans=(
                fmri_truth.shape[
                    1
                ]
            ),
        )
    )

    return (
        predicted_fmri,
        fmri_truth,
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

        truth_coeff_np = np.asarray(
            gt[
                "rbf_connectivity_coefficients"
            ],
            dtype=np.float64,
        )

        centers_np = np.asarray(
            gt[
                "rbf_centers"
            ],
            dtype=np.float64,
        )

        sigma = float(
            np.asarray(
                gt[
                    "rbf_sigma"
                ]
            ).reshape(-1)[0]
        )

        tau_np = np.asarray(
            gt[
                "tau_seconds"
            ],
            dtype=np.float64,
        )

        drive_np = np.asarray(
            gt[
                "intrinsic_drive"
            ],
            dtype=np.float64,
        )

        stimulus_gain_np = np.asarray(
            gt[
                "stimulus_gain"
            ],
            dtype=np.float64,
        )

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

    n_nodes = int(
        truth_coeff_np.shape[
            0
        ]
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
            "d13_rbf",
            False,
        )
    ):
        raise RuntimeError(
            "Dataset is not a D13 RBF benchmark."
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
        "explicit RBF":
            (
                c.GRAPH_MODE
                == "explicit_rbf"
            ),

        "graph_mix=1":
            (
                abs(
                    float(
                        c.GRAPH_MIX
                    )
                    - 1.0
                )
                < 1e-12
            ),

        "fixed gate":
            bool(
                c.CFC_FIX_GATE_TO_ONE
            ),

        "fixed tau":
            bool(
                c.CFC_FIX_TAU_TO_CONSTANT
            ),

        "no node bias":
            bool(
                c.CFC_DISABLE_NODE_BIAS
            ),

        "fixed drive":
            bool(
                c.CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT
            ),

        "drive zero":
            (
                abs(
                    float(
                        c.CFC_FIXED_INTRINSIC_DRIVE_VALUE
                    )
                )
                < 1e-12
            ),

        "protected state":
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

        "no fMRI step":
            not bool(
                c.CFC_USE_FMRI_STEP_INPUT
            ),

        "no residual":
            not bool(
                c.CFC_RESIDUAL_PREDICTION_FROM_LAST_FMRI
            ),

        "two-channel CfC":
            (
                int(
                    c.CFC_BACKBONE_UNITS
                )
                == 2
            ),

        "basis count":
            (
                int(
                    c.EXPLICIT_RBF_NUM_BASIS
                )
                == truth_coeff_np.shape[
                    2
                ]
            ),

        "sigma":
            (
                abs(
                    float(
                        c.EXPLICIT_RBF_SIGMA
                    )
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
            "D13 configuration preflight "
            f"failed: {failed}"
        )

    if not np.allclose(
        tau_np,
        float(
            c.CFC_FIXED_TAU_VALUE
        ),
        atol=1e-12,
    ):
        raise RuntimeError(
            "D13 tau mismatch."
        )

    if not np.allclose(
        drive_np,
        0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "D13 requires drive=0."
        )

    print()
    print(
        "D13 CONFIGURATION PREFLIGHT: PASS"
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
            train_latent.shape[
                1
            ]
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
        parameter.requires_grad_(
            False
        )

    if model.explicit_rbf_graph is None:
        raise RuntimeError(
            "Explicit RBF graph missing."
        )

    raw_coeff = (
        model
        .explicit_rbf_graph
        .raw_coeff
    )

    raw_coeff.requires_grad_(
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
        "explicit_rbf_graph.raw_coeff"
    ]:
        raise RuntimeError(
            "Unexpected D13 trainable "
            f"parameters: {trainable}"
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
    # D13-0 ORACLE PARITY
    # ========================================================

    initial_coeff = (
        raw_coeff
        .detach()
        .clone()
    )

    with torch.no_grad():

        raw_coeff.copy_(
            truth_coeff
        )

        oracle_latent = (
            model.forward_explicit_rbf_sequence(
                all_sensory,
                dt=dt,
            )
        )

        oracle_fmri = (
            observe_exact(
                oracle_latent,
                kernels,
                amplitude,
                tr=tr,
                dt=dt,
                n_scans=(
                    all_fmri.shape[
                        1
                    ]
                ),
            )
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

        raw_coeff.copy_(
            initial_coeff
        )

    print()
    print("D13-0 ORACLE PARITY")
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
            "D13-0 parity FAILED."
        )

    print(
        "D13-0 generator parity: PASS"
    )

    # ========================================================
    # ADAM
    # ========================================================

    optimizer = torch.optim.Adam(
        [
            raw_coeff
        ],
        lr=args.lr,
    )

    best_loss = float(
        "inf"
    )

    best_coeff = (
        raw_coeff
        .detach()
        .clone()
    )

    diagonal = torch.arange(
        n_nodes,
        device=device,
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

            raw_coeff.clamp_(
                -0.5,
                0.5,
            )

            raw_coeff[
                diagonal,
                diagonal,
                :,
            ] = 0.0

        current_loss = float(
            loss.item()
        )

        if current_loss < best_loss:

            best_loss = (
                current_loss
            )

            best_coeff = (
                raw_coeff
                .detach()
                .clone()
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
                f"{current_loss:.6e} "
                f"raw_mse="
                f"{raw_mse:.6e}"
            )

    # Avoid the late-Adam numerical wandering seen
    # in the very-low-loss D12 runs.
    with torch.no_grad():

        raw_coeff.copy_(
            best_coeff
        )

    print(
        "Best Adam normalized loss:",
        best_loss,
    )

    # ========================================================
    # LBFGS POLISH
    # ========================================================

    if args.lbfgs_steps > 0:

        before_lbfgs = (
            raw_coeff
            .detach()
            .clone()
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
                raw_coeff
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

            raw_coeff.clamp_(
                -0.5,
                0.5,
            )

            raw_coeff[
                diagonal,
                diagonal,
                :,
            ] = 0.0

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
                    "restoring best Adam state."
                )

                raw_coeff.copy_(
                    before_lbfgs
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

        learned_coeff_np = (
            model
            .explicit_rbf_coefficients
            .detach()
            .cpu()
            .numpy()
        )

    metrics = d13_metrics(
        truth_coeff_np,
        learned_coeff_np,
        grid=eval_grid_np,
        centers=centers_np,
        sigma=sigma,
    )

    print()
    print("=" * 90)
    print("D13 RESULT")
    print("=" * 90)

    print(
        "Stage:",
        args.stage,
    )

    print(
        "Seed:",
        args.seed,
    )

    print(
        "Train MSE:",
        train_mse,
    )

    print(
        "Test MSE:",
        test_mse,
    )

    for key, value in metrics.items():

        print(
            f"{key}:",
            value,
        )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    prefix = (
        f"D13_{args.stage}_"
        f"seed{args.seed:02d}"
    )

    summary_path = (
        output
        / f"{prefix}_summary.json"
    )

    coeff_path = (
        output
        / f"{prefix}_coefficients.npy"
    )

    function_path = (
        output
        / f"{prefix}_functions.npz"
    )

    if (
        not args.overwrite
        and (
            summary_path.exists()
            or coeff_path.exists()
            or function_path.exists()
        )
    ):
        raise FileExistsError(
            "D13 output already exists. "
            "Use --overwrite."
        )

    np.save(
        coeff_path,
        learned_coeff_np,
    )

    from gbb.analysis.d13_rbf_metrics import (
        functions_from_coefficients,
    )

    truth_functions = (
        functions_from_coefficients(
            truth_coeff_np,
            eval_grid_np,
            centers_np,
            sigma,
        )
    )

    learned_functions = (
        functions_from_coefficients(
            learned_coeff_np,
            eval_grid_np,
            centers_np,
            sigma,
        )
    )

    np.savez_compressed(
        function_path,
        grid=eval_grid_np,
        truth_functions=truth_functions,
        learned_functions=learned_functions,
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