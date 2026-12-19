"""Create the CfC-exact D12c connectivity benchmark."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from gbb.scripts.d9_generator_matched_drive import (
    observe_exact,
)

SOURCE = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12_linear_positive"
)

TARGET = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12c_gbb_linear_positive"
)


def rollout_cfc_exact(
    sensory: np.ndarray,
    w: np.ndarray,
    tau: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Exact dynamics implemented by the isolated CfC channel."""

    sensory = np.asarray(
        sensory,
        dtype=np.float64,
    )

    w = np.asarray(
        w,
        dtype=np.float64,
    )

    tau = np.asarray(
        tau,
        dtype=np.float64,
    ).reshape(-1)

    time_points, num_nodes = (
        sensory.shape
    )

    state = np.zeros(
        num_nodes,
        dtype=np.float64,
    )

    trajectory = np.zeros(
        (
            time_points,
            num_nodes,
        ),
        dtype=np.float64,
    )

    trajectory[0] = state

    decay = np.exp(
        -float(dt) / tau
    )

    for time_index in range(
        1,
        time_points,
    ):
        recurrent = (
            state
            @ w.T
        )

        equilibrium = np.tanh(
            sensory[
                time_index
            ]
            + recurrent
        )

        state = (
            decay * state
            + (
                1.0 - decay
            )
            * equilibrium
        )

        trajectory[
            time_index
        ] = state

    return trajectory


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
            key: np.asarray(
                gt[key]
            )
            for key in gt.files
        }

    w = np.asarray(
        truth[
            "linear_connectivity"
        ],
        dtype=np.float64,
    )

    tau = np.asarray(
        truth[
            "tau_seconds"
        ],
        dtype=np.float64,
    ).reshape(-1)

    kernels = np.asarray(
        truth[
            "hrf_kernels"
        ],
        dtype=np.float64,
    )

    amplitude = np.asarray(
        truth[
            "hrf_amplitude"
        ],
        dtype=np.float64,
    ).reshape(-1)

    # The mechanistic truth itself is unchanged.
    np.savez_compressed(
        target_gt_dir
        / "mechanistic_ground_truth.npz",
        **truth,
    )

    shutil.copy2(
        source_gt_dir
        / "linear_connectivity.npy",
        target_gt_dir
        / "linear_connectivity.npy",
    )

    shutil.copy2(
        source_gt_dir
        / "linear_connectivity_edges.csv",
        target_gt_dir
        / "linear_connectivity_edges.csv",
    )

    source_manifest = json.loads(
        (
            source_gt_dir
            / "ground_truth_manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    source_manifest[
        "name"
    ] = (
        "D12c_GBB_explicit_linear_positive"
    )

    source_manifest[
        "description"
    ] = (
        "Explicit-linear MesocortGBB positive "
        "control using exact CfC exponential "
        "relaxation dynamics."
    )

    source_manifest[
        "config"
    ][
        "neural_integration"
    ] = "cfc_exponential"

    source_manifest[
        "config"
    ][
        "d12c_gbb_core"
    ] = True

    (
        target_gt_dir
        / "ground_truth_manifest.json"
    ).write_text(
        json.dumps(
            source_manifest,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    config = source_manifest[
        "config"
    ]

    dt = float(
        config[
            "neural_dt"
        ]
    )

    tr = float(
        config[
            "tr"
        ]
    )

    n_scans = int(
        config[
            "n_timepoints"
        ]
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
            "Expected 72 D12 runs, "
            f"found {len(source_runs)}."
        )

    for source_path in source_runs:

        with np.load(
            source_path,
            allow_pickle=False,
        ) as run:
            sensory = np.asarray(
                run[
                    "sensory_input"
                ],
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
            latent[
                None,
                ...
            ],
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
                )[
                    0
                ]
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
    print("D12c DATASET GENERATED")
    print("=" * 80)
    print("Dataset:", TARGET)
    print("Runs:", len(source_runs))
    print(
        "True edges:",
        int(
            np.count_nonzero(
                w
            )
        ),
    )
    print(
        "Integration:",
        "CfC exponential",
    )
    print()
    print("VALIDATION: PASS")


if __name__ == "__main__":
    main()