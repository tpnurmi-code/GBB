from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbb.config import activate_config


def primary_output(output):

    if torch.is_tensor(
        output
    ):
        return output

    if isinstance(
        output,
        (tuple, list),
    ):
        for item in output:
            if torch.is_tensor(
                item
            ):
                return item

    if isinstance(
        output,
        dict,
    ):
        for key in [
            "prediction",
            "pred",
            "output",
        ]:
            if key in output:
                return output[
                    key
                ]

    raise TypeError(
        "Could not identify "
        "prediction tensor."
    )


def evaluate(
    model,
    loader,
    adjacency,
    device,
):

    predictions = []
    targets = []

    model.eval()

    with torch.no_grad():

        for (
            fmri,
            stimulus,
            target,
        ) in loader:

            fmri = fmri.to(
                device,
                non_blocking=True,
            )

            stimulus = stimulus.to(
                device,
                non_blocking=True,
            )

            prediction = (
                primary_output(
                    model(
                        fmri,
                        stimulus,
                        adjacency,
                    )
                )
            )

            predictions.append(
                prediction
                .detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            targets.append(
                target
                .detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )

    prediction = np.concatenate(
        predictions
    )

    truth = np.concatenate(
        targets
    )

    mse = float(
        np.mean(
            (
                prediction
                - truth
            ) ** 2
        )
    )

    corr = float(
        np.corrcoef(
            prediction,
            truth,
        )[0, 1]
    )

    return mse, corr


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

    parser.add_argument(
        "--seed",
        type=int,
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

    raw_model = (
        model.module
        if hasattr(
            model,
            "module",
        )
        else model
    )

    adjacency = (
        test_dataset.adjacency
        .to(
            device,
            non_blocking=True,
        )
    )

    baseline_mse, baseline_corr = (
        evaluate(
            model,
            test_loader,
            adjacency,
            device,
        )
    )

    generator = torch.Generator()

    generator.manual_seed(
        10000
        + args.seed
    )

    permutation = torch.randperm(
        train_dataset.num_nodes,
        generator=generator,
    )

    def make_hook(mode):

        def hook(
            module,
            inputs,
            output,
        ):
            del module, inputs

            if mode == "zero_drive":
                return torch.zeros_like(
                    output
                )

            if mode == "uniform_spatial_drive":

                mean = output.mean(
                    dim=1,
                    keepdim=True,
                )

                return mean.expand_as(
                    output
                )

            if mode == "shuffled_spatial_drive":

                perm = permutation.to(
                    output.device
                )

                return output.index_select(
                    1,
                    perm,
                )

            if mode == "sign_flipped_drive":
                return -output

            raise RuntimeError(
                mode
            )

        return hook

    rows = [
        {
            "condition":
                "baseline",
            "mse":
                baseline_mse,
            "corr":
                baseline_corr,
            "mse_ratio":
                1.0,
            "delta_corr":
                0.0,
        }
    ]

    for condition in [
        "zero_drive",
        "uniform_spatial_drive",
        "shuffled_spatial_drive",
        "sign_flipped_drive",
    ]:

        handle = (
            raw_model.cfc
            .drive_head
            .register_forward_hook(
                make_hook(
                    condition
                )
            )
        )

        try:
            mse, corr = evaluate(
                model,
                test_loader,
                adjacency,
                device,
            )
        finally:
            handle.remove()

        rows.append(
            {
                "condition":
                    condition,

                "mse":
                    mse,

                "corr":
                    corr,

                "mse_ratio":
                    mse
                    / baseline_mse,

                "delta_corr":
                    corr
                    - baseline_corr,
            }
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = pd.DataFrame(
        rows
    )

    frame.to_csv(
        args.output
        / "drive_intervention.csv",
        index=False,
    )

    print(
        frame.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
