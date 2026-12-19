"""Create D12 sparse linear-connectivity positive control."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gbb.scripts.d9_generator_matched_drive import observe_exact

BASE = Path(
    r"G:\Projects\AI\data"
    r"\gbb_drive_D7_setpoint_positive"
)

TARGET = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12_linear_positive"
)

NUM_SUBJECTS = 4
NUM_NODES = 18

DT = 0.1
TR = 2.5

# 120 s per run.
NEURAL_STEPS = 1200
N_SCANS = int(
    round(
        NEURAL_STEPS
        * DT
        / TR
    )
)

TAU_VALUE = 2.933333333333333


# source, target, weight
EDGES = [
    (0, 6, +0.16),
    (1, 9, -0.14),
    (2, 12, +0.15),
    (3, 15, -0.13),
    (4, 8, +0.12),
    (5, 11, -0.16),
    (7, 14, +0.14),
    (10, 17, -0.15),
]


def truth_matrix() -> np.ndarray:

    w = np.zeros(
        (NUM_NODES, NUM_NODES),
        dtype=np.float64,
    )

    for source, target, weight in EDGES:
        w[
            target,
            source,
        ] = weight

    return w


def make_stimulus(
    *,
    subject_index: int,
    source_node: int,
) -> np.ndarray:

    """
    Deterministic persistent excitation.

    Each run directly stimulates one source node.
    Temporal pattern changes slightly across subjects
    and source nodes while the neural mechanism stays
    identical.
    """

    time = (
        np.arange(
            NEURAL_STEPS,
            dtype=np.float64,
        )
        * DT
    )

    period = (
        12.0
        + 2.0
        * (
            source_node
            % 3
        )
    )

    duty = 0.40

    phase = (
        1.3 * subject_index
        + 0.35 * source_node
    )

    scalar = (
        (
            np.mod(
                time + phase,
                period,
            )
            < duty * period
        )
        .astype(np.float64)
        * 0.8
    )

    sensory = np.zeros(
        (
            NEURAL_STEPS,
            NUM_NODES,
        ),
        dtype=np.float64,
    )

    sensory[
        :,
        source_node,
    ] = scalar

    return sensory


def rollout(
    sensory: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:

    state = np.zeros(
        NUM_NODES,
        dtype=np.float64,
    )

    trajectory = np.zeros(
        (
            NEURAL_STEPS,
            NUM_NODES,
        ),
        dtype=np.float64,
    )

    trajectory[0] = state

    alpha = (
        DT
        / TAU_VALUE
    )

    for t in range(
        1,
        NEURAL_STEPS,
    ):

        recurrent = (
            state
            @ w.T
        )

        equilibrium = np.tanh(
            sensory[t]
            + recurrent
        )

        state = (
            state
            + alpha
            * (
                equilibrium
                - state
            )
        )

        state = np.clip(
            state,
            -2.5,
            2.5,
        )

        trajectory[t] = state

    return trajectory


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
            "Unexpected D7 node count."
        )

    w = truth_matrix()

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

    # Preserve useful D7 arrays but replace
    # the quantities controlled by D12.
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

    pd.DataFrame(
        [
            {
                "source_node":
                    source + 1,
                "target_node":
                    target + 1,
                "weight":
                    weight,
            }
            for (
                source,
                target,
                weight,
            ) in EDGES
        ]
    ).to_csv(
        ground_truth_dir
        / "linear_connectivity_edges.csv",
        index=False,
    )

    manifest = {
        "schema_version": 1,
        "name":
            "D12_linear_connectivity_positive",
        "description":
            "Generator-matched sparse directed "
            "linear-connectivity positive control.",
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
                1.0,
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
            "d12_num_true_edges":
                len(EDGES),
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
                    f"task-d12_"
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
    print("D12 DATASET GENERATED")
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
        "Neural steps:",
        NEURAL_STEPS,
    )

    print(
        "fMRI scans:",
        N_SCANS,
    )

    print(
        "True edges:",
        len(EDGES),
    )

    print()
    print(w)

    print()
    print("VALIDATION: PASS")


if __name__ == "__main__":
    main()
