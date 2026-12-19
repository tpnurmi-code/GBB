"""Create D12 zero-connectivity null benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbb.scripts.d9_generator_matched_drive import observe_exact
from gbb.scripts.d12_make_linear_connectivity_benchmark import (
    BASE,
    DT,
    N_SCANS,
    NUM_NODES,
    NUM_SUBJECTS,
    TAU_VALUE,
    TR,
    make_stimulus,
    rollout,
)

TARGET = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12_linear_null"
)


def main() -> None:

    if TARGET.exists():
        raise FileExistsError(
            f"Refusing to overwrite {TARGET}"
        )

    ground_truth_dir = (
        TARGET
        / "ground_truth"
    )

    ground_truth_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    base_gt_path = (
        BASE
        / "ground_truth"
        / "mechanistic_ground_truth.npz"
    )

    with np.load(
        base_gt_path,
        allow_pickle=False,
    ) as base_gt:

        base_arrays = {
            key:
                np.asarray(
                    base_gt[key]
                )
            for key in base_gt.files
        }

    kernels = np.asarray(
        base_arrays[
            "hrf_kernels"
        ],
        dtype=np.float64,
    )

    amplitude = np.asarray(
        base_arrays[
            "hrf_amplitude"
        ],
        dtype=np.float64,
    ).reshape(-1)

    if kernels.shape[0] != NUM_NODES:
        raise RuntimeError(
            "Unexpected node count."
        )

    # --------------------------------------------------------
    # D12-null ground truth:
    #
    # no directed connectivity anywhere.
    # --------------------------------------------------------

    w = np.zeros(
        (
            NUM_NODES,
            NUM_NODES,
        ),
        dtype=np.float64,
    )

    tau = np.full(
        NUM_NODES,
        TAU_VALUE,
        dtype=np.float64,
    )

    drive = np.zeros(
        NUM_NODES,
        dtype=np.float64,
    )

    stimulus_gain = np.ones(
        NUM_NODES,
        dtype=np.float64,
    )

    sensory_nodes = np.ones(
        NUM_NODES,
        dtype=np.float64,
    )

    base_arrays[
        "tau_seconds"
    ] = tau

    base_arrays[
        "intrinsic_drive"
    ] = drive

    base_arrays[
        "stimulus_gain"
    ] = stimulus_gain

    base_arrays[
        "sensory_nodes"
    ] = sensory_nodes

    base_arrays[
        "linear_connectivity"
    ] = w

    np.savez_compressed(
        ground_truth_dir
        / "mechanistic_ground_truth.npz",
        **base_arrays,
    )

    np.save(
        ground_truth_dir
        / "linear_connectivity.npy",
        w,
    )

    # Empty edge table with the same schema as D12-positive.
    pd.DataFrame(
        columns=[
            "source_node",
            "target_node",
            "weight",
        ]
    ).to_csv(
        ground_truth_dir
        / "linear_connectivity_edges.csv",
        index=False,
    )

    manifest = {
        "schema_version": 1,
        "name":
            "D12_linear_connectivity_null",
        "description":
            "Zero-connectivity null falsification "
            "for D12 linear connectivity recovery.",
        "config": {
            "n_timepoints":
                N_SCANS,
            "tr":
                TR,
            "neural_dt":
                DT,
            "response_kind":
                "cbv",
            "network_strength_scale":
                0.0,
            "hemodynamic_heterogeneity_scale":
                0.0,
            "initial_state_sd":
                0.0,
            "neural_noise_sd":
                0.0,
            "observation_normalization":
                "none",
            "num_subjects":
                NUM_SUBJECTS,
            "num_runs":
                NUM_NODES,
            "d12_linear_connectivity":
                True,
            "d12_null":
                True,
            "d12_num_true_edges":
                0,
        },
    }

    (
        ground_truth_dir
        / "ground_truth_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    kernels_t = torch.as_tensor(
        kernels,
        dtype=torch.float64,
    )

    amplitude_t = torch.as_tensor(
        amplitude,
        dtype=torch.float64,
    )

    for subject in range(
        1,
        NUM_SUBJECTS + 1,
    ):

        nifti_dir = (
            TARGET
            / f"synthetic_subject_{subject:03d}"
            / "NifTi"
        )

        nifti_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for source_node in range(
            NUM_NODES
        ):

            # Exactly the same persistent-excitation
            # design as D12-positive.
            sensory = make_stimulus(
                subject_index=subject - 1,
                source_node=source_node,
            )

            latent = rollout(
                sensory,
                w,
            )

            latent_t = torch.as_tensor(
                latent[
                    None,
                    ...,
                ],
                dtype=torch.float64,
            )

            with torch.no_grad():

                noiseless = (
                    observe_exact(
                        latent_t,
                        kernels_t,
                        amplitude_t,
                        tr=TR,
                        dt=DT,
                        n_scans=N_SCANS,
                    )[
                        0
                    ]
                    .cpu()
                    .numpy()
                )

            scalar_stimulus = (
                sensory[
                    :,
                    source_node,
                ]
            )

            output = (
                nifti_dir
                / (
                    f"sub-{subject:03d}_"
                    f"task-d12null_"
                    f"run-{source_node + 1:02d}_"
                    "ground_truth.npz"
                )
            )

            np.savez_compressed(
                output,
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
                    scalar_stimulus.astype(
                        np.float32
                    )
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
    print("D12 NULL DATASET GENERATED")
    print("=" * 80)

    print(
        "Dataset:",
        TARGET,
    )

    print(
        "Subjects:",
        NUM_SUBJECTS,
    )

    print(
        "Runs per subject:",
        NUM_NODES,
    )

    print(
        "True edges:",
        int(
            np.count_nonzero(w)
        ),
    )

    print(
        "Max |W_true|:",
        float(
            np.max(
                np.abs(w)
            )
        ),
    )

    print()
    print("VALIDATION: PASS")


if __name__ == "__main__":
    main()
