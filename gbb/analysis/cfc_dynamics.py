"""Data-dependent diagnostics for CfC timescale and retention dynamics."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from gbb.config import activate_config
from gbb.models.factory import build_model


@dataclass
class _MomentAccumulator:
    """Accumulate node-wise first and second moments."""

    total: np.ndarray
    total_sq: np.ndarray
    count: int = 0

    @classmethod
    def zeros(cls, num_nodes: int) -> "_MomentAccumulator":
        return cls(
            total=np.zeros(num_nodes, dtype=np.float64),
            total_sq=np.zeros(num_nodes, dtype=np.float64),
        )

    def update(self, values: torch.Tensor) -> None:
        array = (
            values.detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )

        if (
            array.ndim != 2
            or array.shape[1] != self.total.size
        ):
            raise ValueError(
                "Expected values with shape "
                "(batch, nodes); "
                f"got {tuple(array.shape)}"
            )

        self.total += array.sum(axis=0)
        self.total_sq += np.square(array).sum(
            axis=0
        )
        self.count += int(array.shape[0])

    def mean(self) -> np.ndarray:
        if self.count == 0:
            raise RuntimeError(
                "No CfC observations were accumulated"
            )

        return self.total / self.count

    def sd(self) -> np.ndarray:
        mean = self.mean()

        variance = (
            self.total_sq / self.count
            - np.square(mean)
        )

        return np.sqrt(
            np.maximum(
                variance,
                0.0,
            )
        )


class _CfCDynamicsHook:
    """
    Collect the actual tau, gate, and retention
    used at every CfC integration step.
    """

    def __init__(
        self,
        num_nodes: int,
    ) -> None:

        self.dynamic_tau = (
            _MomentAccumulator.zeros(
                num_nodes
            )
        )

        self.gate = (
            _MomentAccumulator.zeros(
                num_nodes
            )
        )

        self.retention = (
            _MomentAccumulator.zeros(
                num_nodes
            )
        )

        self.dt_total = 0.0
        self.dt_total_sq = 0.0
        self.dt_count = 0

    def __call__(
        self,
        module,
        inputs,
        output,
    ) -> None:

        x, _h_prev, timespan = inputs
        _h_final, tau = output

        tau = (
            tau.detach()
            .float()
        )

        gate = (
            module.last_gate.detach()
            .float()
        )

        dt = (
            module._broadcast_timespan(
                timespan,
                x,
            )
            .detach()
            .float()
        )

        # CfC relaxation term:
        #
        # decay = exp(-dt / tau)
        #
        # h_final =
        #   gate * relaxed
        #   + (1 - gate) * h_prev
        #
        # Therefore the actual coefficient
        # multiplying h_prev is:
        #
        # alpha =
        #   1 - gate * (1 - decay)

        decay = torch.exp(
            -dt
            / tau.clamp_min(
                1e-4
            )
        )

        retention = (
            1.0
            - gate
            * (
                1.0
                - decay
            )
        )

        # tau is scalar per node.
        self.dynamic_tau.update(
            tau.squeeze(-1)
        )

        # gate and alpha exist per hidden feature.
        # Reduce hidden features before accumulating
        # node-wise diagnostics.
        self.gate.update(
            gate.mean(
                dim=-1
            )
        )

        self.retention.update(
            retention.mean(
                dim=-1
            )
        )

        dt_values = (
            dt.reshape(-1)
            .cpu()
            .numpy()
            .astype(
                np.float64,
                copy=False,
            )
        )

        self.dt_total += float(
            dt_values.sum()
        )

        self.dt_total_sq += float(
            np.square(
                dt_values
            ).sum()
        )

        self.dt_count += int(
            dt_values.size
        )

    @property
    def mean_dt(self) -> float:
        if self.dt_count == 0:
            raise RuntimeError(
                "No time steps were accumulated"
            )

        return (
            self.dt_total
            / self.dt_count
        )

    @property
    def sd_dt(self) -> float:
        mean = self.mean_dt

        variance = (
            self.dt_total_sq
            / self.dt_count
            - mean * mean
        )

        return float(
            np.sqrt(
                max(
                    variance,
                    0.0,
                )
            )
        )


def _unwrap_model(model):
    return (
        model.module
        if hasattr(
            model,
            "module",
        )
        else model
    )


def _ground_truth_tau(
    path: Path | None,
) -> np.ndarray | None:

    if path is None:
        return None

    candidate = path

    if candidate.is_dir():
        candidate = (
            candidate
            / "ground_truth"
            / "mechanistic_ground_truth.npz"
        )

    if not candidate.exists():
        raise FileNotFoundError(
            "Ground-truth NPZ not found: "
            f"{candidate}"
        )

    with np.load(
        candidate,
        allow_pickle=False,
    ) as archive:

        return np.asarray(
            archive[
                "tau_seconds"
            ],
            dtype=np.float64,
        ).reshape(-1)


def _correlation_summary(
    truth: np.ndarray,
    estimate: np.ndarray,
) -> dict[str, float | None]:

    if truth.size != estimate.size:
        raise ValueError(
            "Ground truth has "
            f"{truth.size} nodes but "
            "estimate has "
            f"{estimate.size}"
        )

    # Pearson and Spearman correlations are undefined
    # when either vector is effectively constant.
    #
    # Use range rather than ``np.std(...) == 0`` because
    # floating-point roundoff can give a tiny non-zero SD
    # even when every stored value is identical.
    if (
        np.ptp(truth) <= 1e-12
        or np.ptp(estimate) <= 1e-12
    ):
        return {
            "pearson_r": None,
            "spearman_rho": None,
        }

    return {
        "pearson_r": float(
            pearsonr(
                truth,
                estimate,
            ).statistic
        ),
        "spearman_rho": float(
            spearmanr(
                truth,
                estimate,
            ).statistic
        ),
    }


def collect_cfc_dynamics(
    model,
    dataloader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[
    str,
    np.ndarray | float | int,
]:
    """
    Collect data-dependent CfC dynamics from a
    loader without retraining the model.
    """

    raw_model = _unwrap_model(
        model
    )

    hook_state = (
        _CfCDynamicsHook(
            raw_model.num_nodes
        )
    )

    handle = (
        raw_model.cfc
        .register_forward_hook(
            hook_state
        )
    )

    dataset = dataloader.dataset

    if hasattr(
        dataset,
        "dataset",
    ):
        dataset = dataset.dataset

    adjacency = (
        dataset.adjacency.to(
            device,
            non_blocking=True,
        )
    )

    raw_model.eval()

    batches = 0

    try:
        with torch.no_grad():

            for (
                fmri,
                stimulus,
                _target,
            ) in dataloader:

                if (
                    max_batches
                    is not None
                    and batches
                    >= max_batches
                ):
                    break

                fmri = fmri.to(
                    device,
                    non_blocking=True,
                )

                stimulus = (
                    stimulus.to(
                        device,
                        non_blocking=True,
                    )
                )

                raw_model(
                    fmri,
                    stimulus,
                    adjacency,
                )

                batches += 1

    finally:
        handle.remove()

    if batches == 0:
        raise RuntimeError(
            "No validation batches "
            "were processed"
        )

    mean_alpha = (
        hook_state.retention.mean()
    )

    mean_dt = (
        hook_state.mean_dt
    )

    clipped_alpha = np.clip(
        mean_alpha,
        1e-8,
        1.0 - 1e-8,
    )

    # Convert the average actual retention
    # coefficient back into an equivalent
    # first-order persistence timescale.
    #
    # alpha = exp(-dt / tau_eff)
    #
    # tau_eff = -dt / log(alpha)

    effective_tau = (
        -mean_dt
        / np.log(
            clipped_alpha
        )
    )

    return {
        "batches": batches,
        "mean_dt_s": mean_dt,
        "sd_dt_s": hook_state.sd_dt,

        "resting_tau_s": (
            raw_model.cfc
            .get_tau_values()
            .detach()
            .float()
            .cpu()
            .numpy()
        ),

        "mean_dynamic_tau_s": (
            hook_state
            .dynamic_tau
            .mean()
        ),

        "sd_dynamic_tau_s": (
            hook_state
            .dynamic_tau
            .sd()
        ),

        "mean_gate": (
            hook_state
            .gate
            .mean()
        ),

        "sd_gate": (
            hook_state
            .gate
            .sd()
        ),

        "mean_retention_alpha": (
            mean_alpha
        ),

        "sd_retention_alpha": (
            hook_state
            .retention
            .sd()
        ),

        "effective_persistence_tau_s": (
            effective_tau
        ),
    }


def _save_results(
    results: dict[
        str,
        np.ndarray | float | int,
    ],
    *,
    output_dir: Path,
    dataset,
    checkpoint_path: Path,
    checkpoint: dict,
    ground_truth_tau: (
        np.ndarray | None
    ),
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_names = [
        "resting_tau_s",
        "mean_dynamic_tau_s",
        "sd_dynamic_tau_s",
        "mean_gate",
        "sd_gate",
        "mean_retention_alpha",
        "sd_retention_alpha",
        "effective_persistence_tau_s",
    ]

    vectors = {
        name: np.asarray(
            results[name],
            dtype=np.float64,
        )
        for name in vector_names
    }

    frame_data: dict[
        str,
        object,
    ] = {
        "node_index": np.arange(
            dataset.num_nodes,
            dtype=int,
        ),
        "node_id": np.asarray(
            dataset.region_ids,
            dtype=int,
        ),
        "label": list(
            dataset.region_labels
        ),
        **vectors,
    }

    if ground_truth_tau is not None:

        if (
            ground_truth_tau.size
            != dataset.num_nodes
        ):
            raise ValueError(
                "Ground truth has "
                f"{ground_truth_tau.size} "
                "nodes; dataset has "
                f"{dataset.num_nodes}"
            )

        frame_data[
            "ground_truth_tau_s"
        ] = ground_truth_tau

    frame = pd.DataFrame(
        frame_data
    )

    frame.to_csv(
        output_dir
        / "cfc_dynamics.csv",
        index=False,
    )

    for (
        name,
        values,
    ) in vectors.items():

        np.save(
            output_dir
            / f"{name}.npy",
            values,
        )

    epoch = checkpoint.get(
        "epoch"
    )

    loss = checkpoint.get(
        "loss"
    )

    summary: dict[
        str,
        object,
    ] = {
        "checkpoint": str(
            checkpoint_path
        ),

        "checkpoint_epoch": (
            None
            if epoch is None
            else int(epoch)
        ),

        "checkpoint_loss": (
            None
            if loss is None
            else float(loss)
        ),

        "batches": int(
            results[
                "batches"
            ]
        ),

        "mean_dt_s": float(
            results[
                "mean_dt_s"
            ]
        ),

        "sd_dt_s": float(
            results[
                "sd_dt_s"
            ]
        ),
    }

    if ground_truth_tau is not None:

        summary[
            "recovery"
        ] = {

            name: (
                _correlation_summary(
                    ground_truth_tau,
                    vectors[name],
                )
            )

            for name in [
                "resting_tau_s",
                "mean_dynamic_tau_s",
                "mean_gate",
                "mean_retention_alpha",
                "effective_persistence_tau_s",
            ]
        }

    summary_path = (
        output_dir
        / "cfc_dynamics_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as stream:

        json.dump(
            summary,
            stream,
            indent=2,
            allow_nan=False,
        )


def _parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Export data-dependent CfC "
            "tau, gate, retention, and "
            "effective persistence from "
            "an existing checkpoint."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help=(
            "Synthetic dataset root or "
            "mechanistic_ground_truth.npz."
        ),
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--device",
        type=int,
        default=0,
    )

    return parser.parse_args()


def main() -> None:

    args = _parse_args()

    activate_config(
        args.config,
        data_dir=args.data_dir,
    )

    from gbb.config import config
    from gbb.training.train import (
        _build_datasets_and_loaders,
        _make_device,
    )

    device = _make_device(
        args.device
    )

    (
        _all_runs,
        train_dataset,
        test_dataset,
        _train_loader,
        test_loader,
        _train_sampler,
    ) = (
        _build_datasets_and_loaders(
            rank=0,
            world_size=1,
        )
    )

    model = build_model(
        num_nodes=(
            train_dataset.num_nodes
        ),
        time_points=int(
            config.WINDOW_SIZE
        ),
        sensory_mask=(
            train_dataset
            .sensory_mask
        ),
        model_type=(
            config.MODEL_TYPE
        ),
        use_hemodynamic_head=bool(
            config
            .USE_HEMODYNAMIC_HEAD
        ),
        allow_all_nodes=bool(
            config
            .ALLOW_ALL_NODES_STIMULUS
        ),
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    results = (
        collect_cfc_dynamics(
            model,
            test_loader,
            device,
            max_batches=(
                args.max_batches
            ),
        )
    )

    truth = _ground_truth_tau(
        args.ground_truth
    )

    _save_results(
        results,
        output_dir=args.output,
        dataset=test_dataset,
        checkpoint_path=(
            args.checkpoint
        ),
        checkpoint=checkpoint,
        ground_truth_tau=truth,
    )

    print(
        "CfC dynamics export "
        "complete."
    )

    print(
        "Output directory:",
        args.output,
    )

    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch"
        ),
    )

    print(
        "Validation batches:",
        results[
            "batches"
        ],
    )

    print(
        "Mean dt (s):",
        results[
            "mean_dt_s"
        ],
    )

    if truth is not None:

        summary_path = (
            args.output
            / "cfc_dynamics_summary.json"
        )

        print(
            summary_path.read_text(
                encoding="utf-8"
            )
        )


if __name__ == "__main__":
    main()
