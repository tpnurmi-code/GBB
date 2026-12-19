from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from gbb.config import activate_config


def metrics(
    truth: np.ndarray,
    estimate: np.ndarray,
) -> dict[str, float | None]:

    truth = np.asarray(
        truth,
        dtype=float,
    )

    estimate = np.asarray(
        estimate,
        dtype=float,
    )

    mae = float(
        np.mean(
            np.abs(
                estimate - truth
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                (
                    estimate - truth
                ) ** 2
            )
        )
    )

    if (
        np.std(truth) < 1e-12
        or np.std(estimate) < 1e-12
    ):
        r = None
        rho = None
        slope = None
        intercept = None
    else:
        r = float(
            pearsonr(
                truth,
                estimate,
            ).statistic
        )

        rho = float(
            spearmanr(
                truth,
                estimate,
            ).statistic
        )

        slope, intercept = (
            np.polyfit(
                truth,
                estimate,
                1,
            )
        )

        slope = float(
            slope
        )

        intercept = float(
            intercept
        )

    mx = float(
        np.mean(truth)
    )

    my = float(
        np.mean(estimate)
    )

    vx = float(
        np.var(truth)
    )

    vy = float(
        np.var(estimate)
    )

    covariance = float(
        np.mean(
            (
                truth - mx
            )
            * (
                estimate - my
            )
        )
    )

    denominator = (
        vx
        + vy
        + (
            mx - my
        ) ** 2
    )

    ccc = (
        None
        if denominator == 0.0
        else float(
            2.0
            * covariance
            / denominator
        )
    )

    nonzero = (
        np.abs(truth)
        > 1e-12
    )

    if np.any(nonzero):
        sign_accuracy = float(
            np.mean(
                np.sign(
                    estimate[
                        nonzero
                    ]
                )
                == np.sign(
                    truth[
                        nonzero
                    ]
                )
            )
        )
    else:
        sign_accuracy = None

    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "mae": mae,
        "rmse": rmse,
        "regression_slope": slope,
        "regression_intercept": intercept,
        "lin_ccc": ccc,
        "sign_accuracy": sign_accuracy,
    }


def main() -> None:

    parser = argparse.ArgumentParser()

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

    args = parser.parse_args()

    activate_config(
        args.config,
        data_dir=args.data_dir,
    )

    from gbb.config import config as c
    from gbb.models.factory import build_model
    from gbb.training.train import (
        _build_datasets_and_loaders,
        _make_device,
    )

    device = _make_device(0)

    (
        _all_runs,
        train_dataset,
        test_dataset,
        _train_loader,
        test_loader,
        _,
    ) = _build_datasets_and_loaders(
        rank=0,
        world_size=1,
    )

    model = build_model(
        num_nodes=train_dataset.num_nodes,
        time_points=int(
            c.WINDOW_SIZE
        ),
        sensory_mask=train_dataset.sensory_mask,
        model_type=c.MODEL_TYPE,
        use_hemodynamic_head=bool(
            c.USE_HEMODYNAMIC_HEAD
        ),
        allow_all_nodes=bool(
            c.ALLOW_ALL_NODES_STIMULUS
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

    model.eval()

    raw_model = (
        model.module
        if hasattr(
            model,
            "module",
        )
        else model
    )

    static_drive = (
        raw_model.cfc
        .get_intrinsic_drive()
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    captured = []

    def drive_hook(
        module,
        inputs,
        output,
    ):
        del inputs, output

        drive = (
            module.last_intrinsic_drive
        )

        if drive is None:
            raise RuntimeError(
                "CfC did not expose "
                "last_intrinsic_drive."
            )

        captured.append(
            drive.detach()
            .float()
            .cpu()
            .squeeze(-1)
        )

    handle = (
        raw_model.cfc
        .register_forward_hook(
            drive_hook
        )
    )

    adjacency = (
        test_dataset.adjacency
        .to(
            device,
            non_blocking=True,
        )
    )

    try:
        with torch.no_grad():

            for (
                fmri,
                stimulus,
                _target,
            ) in test_loader:

                fmri = fmri.to(
                    device,
                    non_blocking=True,
                )

                stimulus = stimulus.to(
                    device,
                    non_blocking=True,
                )

                model(
                    fmri,
                    stimulus,
                    adjacency,
                )

    finally:
        handle.remove()

    if not captured:
        raise RuntimeError(
            "No dynamic intrinsic-drive "
            "values were captured."
        )

    dynamic_samples = (
        torch.cat(
            captured,
            dim=0,
        )
        .numpy()
    )

    dynamic_mean = (
        dynamic_samples.mean(
            axis=0
        )
    )

    dynamic_sd = (
        dynamic_samples.std(
            axis=0
        )
    )

    gt = pd.read_csv(
        args.data_dir
        / "ground_truth"
        / "node_ground_truth.csv"
    )

    if len(gt) != len(
        static_drive
    ):
        raise RuntimeError(
            "Ground truth and model "
            "node counts disagree."
        )

    truth = (
        gt[
            "intrinsic_drive"
        ]
        .to_numpy(
            dtype=float
        )
    )

    output = pd.DataFrame(
        {
            "node_index":
                np.arange(
                    len(truth)
                ),

            "label":
                gt["label"].astype(str),

            "ground_truth_intrinsic_drive":
                truth,

            "resting_intrinsic_drive":
                static_drive,

            "mean_dynamic_intrinsic_drive":
                dynamic_mean,

            "sd_dynamic_intrinsic_drive":
                dynamic_sd,
        }
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        args.output
        / "cfc_drive.csv",
        index=False,
    )

    np.save(
        args.output
        / "resting_intrinsic_drive.npy",
        static_drive,
    )

    np.save(
        args.output
        / "mean_dynamic_intrinsic_drive.npy",
        dynamic_mean,
    )

    np.save(
        args.output
        / "sd_dynamic_intrinsic_drive.npy",
        dynamic_sd,
    )

    summary = {
        "checkpoint":
            str(
                args.checkpoint
            ),

        "checkpoint_epoch":
            checkpoint.get(
                "epoch"
            ),

        "checkpoint_loss":
            checkpoint.get(
                "loss"
            ),

        "dynamic_samples":
            int(
                dynamic_samples.shape[0]
            ),

        "static_intrinsic_drive":
            metrics(
                truth,
                static_drive,
            ),

        "mean_dynamic_intrinsic_drive":
            metrics(
                truth,
                dynamic_mean,
            ),
    }

    (
        args.output
        / "cfc_drive_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
