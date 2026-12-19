from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gbb.config import activate_config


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
        "--results-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--label",
        required=True,
    )

    args = parser.parse_args()

    activate_config(
        args.config,
        data_dir=args.data_dir,
    )

    from gbb.analysis.map_export import (
        save_mechanistic_atlas,
    )
    from gbb.config import config as c
    from gbb.models.factory import build_model
    from gbb.training.train import (
        _build_datasets_and_loaders,
        _make_device,
    )

    device = _make_device(0)

    (
        all_runs,
        train_dataset,
        test_dataset,
        _train_loader,
        _test_loader,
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

    mask_path = (
        all_runs[0].get(
            "mask",
            c.MASK_FILE,
        )
    )

    output = (
        save_mechanistic_atlas(
            model=model,
            mask_path=mask_path,
            output_dir=args.results_dir,
            masker=test_dataset.masker,
            dataloader=None,
            datestring=args.label,
        )
    )

    print(
        "Epoch:",
        checkpoint.get(
            "epoch"
        ),
    )

    print(
        "Loss:",
        checkpoint.get(
            "loss"
        ),
    )

    print(
        "Maps:",
        output,
    )


if __name__ == "__main__":
    main()
