"""D12 generator-matched linear-connectivity recovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbb.scripts.d9_generator_matched_drive import (
    concordance,
    load_runs,
    manifest_config,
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
        "--stage",
        choices=(
            "latent",
            "noiseless_fmri",
        ),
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
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--parity-tol",
        type=float,
        default=5e-7,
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


def rollout_linear(
    w,
    initial_state,
    sensory,
    tau,
    dt,
):

    """
    W convention:
        W[target, source]

    initial_state:
        (B,N)

    sensory:
        (B,T,N)
    """

    state = initial_state

    states = [
        state
    ]

    alpha = (
        float(dt)
        / tau
    )

    for t in range(
        1,
        sensory.shape[1],
    ):

        recurrent = (
            state
            @ w.T
        )

        equilibrium = torch.tanh(
            sensory[
                :,
                t,
                :
            ]
            + recurrent
        )

        state = (
            state
            + alpha[
                None,
                :
            ]
            * (
                equilibrium
                - state
            )
        )

        state = torch.clamp(
            state,
            -2.5,
            2.5,
        )

        states.append(
            state
        )

    return torch.stack(
        states,
        dim=1,
    )


def predict_stage(
    w,
    *,
    latent_truth,
    sensory,
    tau,
    kernels,
    amplitude,
    tr,
    dt,
    stage,
    target,
):

    predicted_latent = (
        rollout_linear(
            w,
            latent_truth[
                :,
                0,
                :
            ],
            sensory,
            tau,
            dt,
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
                target.shape[1]
            ),
        )
    )

    return (
        predicted_fmri,
        target,
    )


def topology_metrics(
    truth,
    learned,
):

    n = truth.shape[0]

    offdiag = (
        ~np.eye(
            n,
            dtype=bool,
        )
    )

    truth_values = truth[
        offdiag
    ]

    learned_values = learned[
        offdiag
    ]

    labels = (
        np.abs(
            truth_values
        )
        > 1e-12
    )

    scores = np.abs(
        learned_values
    )

    positives = scores[
        labels
    ]

    negatives = scores[
        ~labels
    ]

    # Pairwise AUROC.
    comparisons = (
        positives[
            :,
            None
        ]
        - negatives[
            None,
            :
        ]
    )

    auroc = float(
        np.mean(
            comparisons > 0
        )
        +
        0.5
        * np.mean(
            comparisons == 0
        )
    )

    order = np.argsort(
        -scores
    )

    sorted_labels = (
        labels[
            order
        ]
        .astype(np.float64)
    )

    cumulative_tp = np.cumsum(
        sorted_labels
    )

    precision_curve = (
        cumulative_tp
        / np.arange(
            1,
            len(sorted_labels) + 1,
        )
    )

    n_true = int(
        labels.sum()
    )

    auprc = float(
        np.sum(
            precision_curve
            * sorted_labels
        )
        / n_true
    )

    top_k = order[
        :n_true
    ]

    precision_at_k = float(
        labels[
            top_k
        ].mean()
    )

    recall_at_k = float(
        labels[
            top_k
        ].sum()
        / n_true
    )

    truth_edges = (
        truth_values[
            labels
        ]
    )

    learned_edges = (
        learned_values[
            labels
        ]
    )

    edge_r = float(
        np.corrcoef(
            truth_edges,
            learned_edges,
        )[
            0,
            1
        ]
    )

    slope, intercept = np.polyfit(
        truth_edges,
        learned_edges,
        1,
    )

    sign_accuracy = float(
        np.mean(
            np.sign(
                truth_edges
            )
            ==
            np.sign(
                learned_edges
            )
        )
    )

    edge_rmse = float(
        np.sqrt(
            np.mean(
                (
                    learned_edges
                    - truth_edges
                )
                ** 2
            )
        )
    )

    nonedge_rmse = float(
        np.sqrt(
            np.mean(
                learned_values[
                    ~labels
                ]
                ** 2
            )
        )
    )

    edge_ccc = float(
        concordance(
            truth_edges,
            learned_edges,
        )
    )

    reversed_values = []

    targets, sources = np.where(
        np.abs(truth)
        > 1e-12
    )

    for target, source in zip(
        targets,
        sources,
    ):

        reversed_values.append(
            abs(
                learned[
                    source,
                    target,
                ]
            )
        )

    return {
        "auroc":
            auroc,
        "auprc":
            auprc,
        "precision_at_k":
            precision_at_k,
        "recall_at_k":
            recall_at_k,
        "k":
            n_true,
        "edge_pearson_r":
            edge_r,
        "edge_slope":
            float(slope),
        "edge_intercept":
            float(intercept),
        "edge_ccc":
            edge_ccc,
        "sign_accuracy":
            sign_accuracy,
        "edge_rmse":
            edge_rmse,
        "nonedge_rmse":
            nonedge_rmse,
        "mean_reverse_edge_leakage":
            float(
                np.mean(
                    reversed_values
                )
            ),
    }



# ============================================================
# ZERO-CONNECTIVITY NULL METRICS
# ============================================================


def null_metrics(
    learned,
):

    n = learned.shape[0]

    offdiag = (
        ~np.eye(
            n,
            dtype=bool,
        )
    )

    values = np.asarray(
        learned[
            offdiag
        ],
        dtype=np.float64,
    )

    absolute = np.abs(
        values
    )

    return {
        "null_truth":
            True,

        "num_true_edges":
            0,

        "weight_rmse":
            float(
                np.sqrt(
                    np.mean(
                        values ** 2
                    )
                )
            ),

        "weight_mae":
            float(
                np.mean(
                    absolute
                )
            ),

        "weight_max_abs":
            float(
                np.max(
                    absolute
                )
            ),

        "weight_fro_norm":
            float(
                np.linalg.norm(
                    values
                )
            ),

        "count_abs_gt_1e_2":
            int(
                np.sum(
                    absolute > 1e-2
                )
            ),

        "count_abs_gt_1e_3":
            int(
                np.sum(
                    absolute > 1e-3
                )
            ),

        "count_abs_gt_1e_4":
            int(
                np.sum(
                    absolute > 1e-4
                )
            ),
    }


def connectivity_metrics(
    truth,
    learned,
):

    n = truth.shape[0]

    offdiag = (
        ~np.eye(
            n,
            dtype=bool,
        )
    )

    num_true = int(
        np.sum(
            np.abs(
                truth[
                    offdiag
                ]
            )
            > 1e-12
        )
    )

    if num_true == 0:

        return null_metrics(
            learned
        )

    return topology_metrics(
        truth,
        learned,
    )


def parity_check(
    runs,
    truth_w,
    tau,
    kernels,
    amplitude,
    *,
    tr,
    dt,
    tol,
):

    (
        latent,
        sensory,
        noiseless,
        _observed,
    ) = stack_runs(
        runs
    )

    with torch.no_grad():

        predicted_latent = (
            rollout_linear(
                truth_w,
                latent[
                    :,
                    0,
                    :
                ],
                sensory,
                tau,
                dt,
            )
        )

        predicted_fmri = (
            observe_exact(
                predicted_latent,
                kernels,
                amplitude,
                tr=tr,
                dt=dt,
                n_scans=(
                    noiseless
                    .shape[1]
                ),
            )
        )

    latent_error = float(
        torch.max(
            torch.abs(
                predicted_latent
                - latent
            )
        )
        .cpu()
    )

    fmri_error = float(
        torch.max(
            torch.abs(
                predicted_fmri
                - noiseless
            )
        )
        .cpu()
    )

    print()
    print("D12-0 ORACLE PARITY")

    print(
        "Oracle latent max abs error:",
        latent_error,
    )

    print(
        "Oracle noiseless-fMRI max abs error:",
        fmri_error,
    )

    if (
        latent_error > tol
        or fmri_error > tol
    ):

        raise RuntimeError(
            "D12-0 parity FAILED. "
            "Do not train D12."
        )

    print(
        "D12-0 generator parity: PASS"
    )


def main():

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

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        args.device
    )

    config = manifest_config(
        data
    )

    if not bool(
        config.get(
            "d12_linear_connectivity",
            False,
        )
    ):

        raise RuntimeError(
            "Dataset is not marked as D12."
        )

    if (
        str(
            config.get(
                "observation_normalization",
                "",
            )
        ).lower()
        != "none"
    ):

        raise RuntimeError(
            "D12 requires "
            "observation_normalization='none'."
        )

    tr = float(
        config["tr"]
    )

    dt = float(
        config["neural_dt"]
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

        sensory_nodes_np = np.asarray(
            gt[
                "sensory_nodes"
            ],
            dtype=np.float64,
        ).reshape(-1)

    n_nodes = int(
        tau_np.size
    )

    if truth_w_np.shape != (
        n_nodes,
        n_nodes,
    ):
        raise RuntimeError(
            "Connectivity matrix shape mismatch."
        )

    if not np.allclose(
        drive_np,
        0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "D12 expects intrinsic drive = 0."
        )

    if not np.allclose(
        tau_np,
        tau_np[0],
        atol=1e-12,
    ):
        raise RuntimeError(
            "D12 expects fixed tau."
        )

    truth_w = torch.as_tensor(
        truth_w_np,
        dtype=torch.float64,
        device=device,
    )

    tau = torch.as_tensor(
        tau_np,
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

    runs = load_runs(
        data,
        n_nodes=n_nodes,
        sensory_mask=(
            sensory_nodes_np
        ),
        stimulus_gain=(
            stimulus_gain_np
        ),
        device=device,
    )

    (
        train_runs,
        test_runs,
    ) = split_runs(
        runs,
        args.split_seed,
    )

    parity_check(
        runs,
        truth_w,
        tau,
        kernels,
        amplitude,
        tr=tr,
        dt=dt,
        tol=args.parity_tol,
    )

    (
        train_latent,
        train_sensory,
        train_noiseless,
        _,
    ) = stack_runs(
        train_runs
    )

    (
        test_latent,
        test_sensory,
        test_noiseless,
        _,
    ) = stack_runs(
        test_runs
    )

    train_target = (
        train_latent
        if args.stage == "latent"
        else train_noiseless
    )

    test_target = (
        test_latent
        if args.stage == "latent"
        else test_noiseless
    )

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        args.seed
    )

    raw_w = torch.nn.Parameter(
        (
            0.01
            * torch.randn(
                n_nodes,
                n_nodes,
                generator=generator,
                dtype=torch.float64,
            )
        ).to(
            device
        )
    )

    offdiag = (
        1.0
        - torch.eye(
            n_nodes,
            dtype=torch.float64,
            device=device,
        )
    )

    def current_w():

        return (
            raw_w
            * offdiag
        )

    def train_prediction():

        return predict_stage(
            current_w(),
            latent_truth=(
                train_latent
            ),
            sensory=(
                train_sensory
            ),
            tau=tau,
            kernels=kernels,
            amplitude=amplitude,
            tr=tr,
            dt=dt,
            stage=args.stage,
            target=train_target,
        )

    optimizer = torch.optim.Adam(
        [
            raw_w
        ],
        lr=args.lr,
    )

    for step in range(
        args.steps
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction, target = (
            train_prediction()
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

            raw_w.diagonal().zero_()

        if (
            step == 0
            or
            (step + 1) % 100 == 0
            or
            step + 1 == args.steps
        ):

            raw_mse = float(
                torch.mean(
                    (
                        prediction
                        - target
                    ).square()
                )
                .detach()
                .cpu()
            )

            print(
                f"Adam "
                f"{step + 1:4d}/"
                f"{args.steps} "
                f"normalized_loss="
                f"{float(loss.detach().cpu()):.6e} "
                f"raw_mse="
                f"{raw_mse:.6e}"
            )

    if args.lbfgs_steps > 0:

        lbfgs = torch.optim.LBFGS(
            [
                raw_w
            ],
            lr=0.5,
            max_iter=(
                args.lbfgs_steps
            ),
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )

        def closure():

            lbfgs.zero_grad(
                set_to_none=True
            )

            prediction, target = (
                train_prediction()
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

            raw_w.diagonal().zero_()

    def evaluate(
        latent,
        sensory,
        target,
    ):

        with torch.no_grad():

            prediction, actual = (
                predict_stage(
                    current_w(),
                    latent_truth=latent,
                    sensory=sensory,
                    tau=tau,
                    kernels=kernels,
                    amplitude=amplitude,
                    tr=tr,
                    dt=dt,
                    stage=args.stage,
                    target=target,
                )
            )

        return float(
            torch.mean(
                (
                    prediction
                    - actual
                ).square()
            )
            .cpu()
        )

    train_mse = evaluate(
        train_latent,
        train_sensory,
        train_target,
    )

    test_mse = evaluate(
        test_latent,
        test_sensory,
        test_target,
    )

    learned_np = (
        current_w()
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    metrics = connectivity_metrics(
        truth_w_np,
        learned_np,
    )

    prefix = (
        f"D12_{args.stage}_"
        f"seed{args.seed:02d}"
    )

    edge_rows = []

    for target in range(
        n_nodes
    ):

        for source in range(
            n_nodes
        ):

            if source == target:
                continue

            edge_rows.append(
                {
                    "source_node":
                        source + 1,
                    "target_node":
                        target + 1,
                    "truth_weight":
                        truth_w_np[
                            target,
                            source,
                        ],
                    "learned_weight":
                        learned_np[
                            target,
                            source,
                        ],
                    "abs_learned_weight":
                        abs(
                            learned_np[
                                target,
                                source,
                            ]
                        ),
                    "is_true_edge":
                        int(
                            abs(
                                truth_w_np[
                                    target,
                                    source,
                                ]
                            )
                            > 1e-12
                        ),
                }
            )

    pd.DataFrame(
        edge_rows
    ).to_csv(
        output
        / (
            prefix
            + "_edges.csv"
        ),
        index=False,
    )

    np.save(
        output
        / (
            prefix
            + "_connectivity.npy"
        ),
        learned_np,
    )

    summary = {
        "stage":
            args.stage,
        "seed":
            args.seed,
        "split_seed":
            args.split_seed,
        "train_mse":
            train_mse,
        "test_mse":
            test_mse,
        "metrics":
            metrics,
    }

    json_path = (
        output
        / (
            prefix
            + "_summary.json"
        )
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 90)
    print("D12 RESULT")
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

    print()
    print(
        "Learned W:"
    )

    print(
        learned_np
    )

    print()
    print(
        "Saved:",
        json_path,
    )


if __name__ == "__main__":
    main()
