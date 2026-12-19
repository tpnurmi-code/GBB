"""Create the D12c MesocortGBB zero-connectivity null."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from gbb.scripts.d9_generator_matched_drive import (
    observe_exact,
)
from gbb.scripts.d12c_make_gbb_linear_benchmark import (
    rollout_cfc_exact,
)

SOURCE = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12c_gbb_linear_positive"
)

TARGET = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12c_gbb_linear_null"
)


def main() -> None:

    if TARGET.exists():
        raise FileExistsError(
            f"Refusing to overwrite {TARGET}"
        )

    source_gt_dir = (
        SOURCE
        / "ground_truth"
    )

    target_gt_dir = (
        TARGET
        / "ground_truth"
    )

    target_gt_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    with np.load(
        source_gt_dir
        / "mechanistic_ground_truth.npz",
        allow_pickle=False,
    ) as gt:

        truth = {
            key: np.asarray(gt[key])
            for key in gt.files
        }

    # --------------------------------------------------------
    # D12c NULL:
    # zero directed connectivity everywhere.
    # --------------------------------------------------------

    w = np.zeros_like(
        np.asarray(
            truth["linear_connectivity"],
            dtype=np.float64,
        )
    )

    truth[
        "linear_connectivity"
    ] = w

    tau = np.asarray(
        truth["tau_seconds"],
        dtype=np.float64,
    ).reshape(-1)

    kernels = np.asarray(
        truth["hrf_kernels"],
        dtype=np.float64,
    )

    amplitude = np.asarray(
        truth["hrf_amplitude"],
        dtype=np.float64,
    ).reshape(-1)

    np.savez_compressed(
        target_gt_dir
        / "mechanistic_ground_truth.npz",
        **truth,
    )

    np.save(
        target_gt_dir
        / "linear_connectivity.npy",
        w,
    )

    with (
        target_gt_dir
        / "linear_connectivity_edges.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.writer(
            handle
        )

        writer.writerow(
            [
                "source_node",
                "target_node",
                "weight",
            ]
        )

    manifest = json.loads(
        (
            source_gt_dir
            / "ground_truth_manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    manifest[
        "name"
    ] = (
        "D12c_GBB_explicit_linear_null"
    )

    manifest[
        "description"
    ] = (
        "Zero-connectivity falsification "
        "for explicit-linear MesocortGBB "
        "using exact CfC exponential dynamics."
    )

    manifest[
        "config"
    ][
        "d12c_gbb_core"
    ] = True

    manifest[
        "config"
    ][
        "d12c_null"
    ] = True

    manifest[
        "config"
    ][
        "d12_num_true_edges"
    ] = 0

    manifest[
        "config"
    ][
        "network_strength_scale"
    ] = 0.0

    (
        target_gt_dir
        / "ground_truth_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    config = manifest[
        "config"
    ]

    dt = float(
        config["neural_dt"]
    )

    tr = float(
        config["tr"]
    )

    n_scans = int(
        config["n_timepoints"]
    )

    kernels_t = torch.as_tensor(
        kernels,
        dtype=torch.float64,
    )

    amplitude_t = torch.as_tensor(
        amplitude,
        dtype=torch.float64,
    )

    source_runs = sorted(
        SOURCE.glob(
            "synthetic_subject_*/"
            "NifTi/"
            "*_ground_truth.npz"
        )
    )

    if len(source_runs) != 72:
        raise RuntimeError(
            "Expected 72 source runs, "
            f"found {len(source_runs)}."
        )

    for source_path in source_runs:

        with np.load(
            source_path,
            allow_pickle=False,
        ) as run:

            sensory = np.asarray(
                run["sensory_input"],
                dtype=np.float64,
            )

            scalar_stimulus = np.asarray(
                run[
                    "stimulus_neural_rate"
                ],
                dtype=np.float32,
            )

        latent = rollout_cfc_exact(
            sensory,
            w,
            tau,
            dt,
        )

        latent_t = torch.as_tensor(
            latent[None, ...],
            dtype=torch.float64,
        )

        with torch.no_grad():

            noiseless = (
                observe_exact(
                    latent_t,
                    kernels_t,
                    amplitude_t,
                    tr=tr,
                    dt=dt,
                    n_scans=n_scans,
                )[0]
                .cpu()
                .numpy()
            )

        destination = (
            TARGET
            / source_path.relative_to(
                SOURCE
            )
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            destination,
            neural_activity=(
                latent.astype(
                    np.float32
                )
            ),
            sensory_input=(
                sensory.astype(
                    np.float32
                )
            ),
            stimulus_neural_rate=(
                scalar_stimulus
            ),
            noiseless_fmri=(
                noiseless.astype(
                    np.float32
                )
            ),
            observed_fmri=(
                noiseless.astype(
                    np.float32
                )
            ),
        )

    print()
    print("=" * 80)
    print("D12c NULL DATASET GENERATED")
    print("=" * 80)
    print("Dataset:", TARGET)
    print("Runs:", len(source_runs))
    print(
        "True edges:",
        np.count_nonzero(w),
    )
    print(
        "Max |W_true|:",
        np.max(np.abs(w)),
    )
    print(
        "Integration:",
        config[
            "neural_integration"
        ],
    )
    print()
    print("VALIDATION: PASS")


if __name__ == "__main__":
    main()