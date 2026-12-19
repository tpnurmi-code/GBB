"""Create D13 nonlinear RBF connectivity benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from gbb.analysis.d13_rbf_metrics import (
    anchored_rbf_basis,
)
from gbb.scripts.d9_generator_matched_drive import (
    observe_exact,
)

SOURCE_GT = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D12c_gbb_linear_positive"
    r"\ground_truth"
    r"\mechanistic_ground_truth.npz"
)

DATA_ROOT = Path(
    r"G:\Projects\AI\data"
)

NUM_SUBJECTS = 4
NUM_NODES = 18

DT = 0.1
TR = 2.5

NEURAL_STEPS = 1200
N_SCANS = 48

TAU_VALUE = 2.933333333333333

NUM_BASIS = 5
CENTERS = np.linspace(
    -0.8,
    0.8,
    NUM_BASIS,
    dtype=np.float64,
)

SIGMA = 0.30

EVAL_MIN = -0.55
EVAL_MAX = +0.55

BLOCK_STEPS = 80

STIMULUS_LEVELS = np.asarray(
    [
        0.0,
        +1.0,
        +0.5,
        -1.0,
        -0.5,
        +0.8,
        -0.8,
        0.0,
    ],
    dtype=np.float64,
)


# source, target, signed local gain, template id
EDGES = [
    (0, 6, +0.16, 0),
    (1, 9, -0.14, 1),
    (2, 12, +0.15, 2),
    (3, 15, -0.13, 0),
    (4, 8, +0.12, 1),
    (5, 11, -0.16, 2),
    (7, 14, +0.14, 0),
    (10, 17, -0.15, 1),
]


RAW_TEMPLATES = np.asarray(
    [
        [
            -0.6,
            -1.0,
            0.0,
            +1.0,
            +0.6,
        ],
        [
            -0.2,
            -1.2,
            0.0,
            +1.2,
            +0.2,
        ],
        [
            -1.0,
            -0.1,
            0.0,
            +0.1,
            +1.0,
        ],
    ],
    dtype=np.float64,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "positive",
            "null",
        ],
        required=True,
    )

    return parser.parse_args()


def normalized_templates() -> np.ndarray:
    """Normalize every template to df/dz|0 = +1."""

    phi_zero = np.exp(
        -0.5
        * (
            CENTERS
            / SIGMA
        ) ** 2
    )

    derivative_basis_zero = (
        CENTERS
        / (
            SIGMA ** 2
        )
        * phi_zero
    )

    templates = []

    for raw in RAW_TEMPLATES:

        derivative = float(
            np.dot(
                raw,
                derivative_basis_zero,
            )
        )

        if abs(
            derivative
        ) < 1e-10:
            raise RuntimeError(
                "RBF template has zero "
                "derivative at the origin."
            )

        templates.append(
            raw
            / derivative
        )

    return np.asarray(
        templates,
        dtype=np.float64,
    )


def make_coefficients(
    mode: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:

    templates = (
        normalized_templates()
    )

    coefficients = np.zeros(
        (
            NUM_NODES,
            NUM_NODES,
            NUM_BASIS,
        ),
        dtype=np.float64,
    )

    if mode == "positive":

        for (
            source,
            target,
            gain,
            template_id,
        ) in EDGES:

            coefficients[
                target,
                source,
                :,
            ] = (
                float(gain)
                * templates[
                    template_id
                ]
            )

    return (
        coefficients,
        templates,
    )


def make_stimulus(
    subject_index: int,
    source_node: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:

    block_index = (
        np.arange(
            NEURAL_STEPS
        )
        // BLOCK_STEPS
    )

    phase = (
        2
        * subject_index
        + source_node
    ) % len(
        STIMULUS_LEVELS
    )

    level_index = (
        block_index
        + phase
    ) % len(
        STIMULUS_LEVELS
    )

    scalar = (
        STIMULUS_LEVELS[
            level_index
        ]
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

    return (
        scalar,
        sensory,
    )


def recurrent_message(
    state: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:

    basis = anchored_rbf_basis(
        state,
        CENTERS,
        SIGMA,
    )

    # coefficients:
    #   target, source, basis
    #
    # basis:
    #   source, basis
    #
    # result:
    #   target
    return np.einsum(
        "tsk,sk->t",
        coefficients,
        basis,
    )


def rollout(
    sensory: np.ndarray,
    coefficients: np.ndarray,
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

    trajectory[
        0
    ] = state

    decay = float(
        np.exp(
            -DT
            / TAU_VALUE
        )
    )

    for time_index in range(
        1,
        NEURAL_STEPS,
    ):

        recurrent = (
            recurrent_message(
                state,
                coefficients,
            )
        )

        equilibrium = np.tanh(
            sensory[
                time_index
            ]
            + recurrent
        )

        state = (
            decay
            * state
            + (
                1.0
                - decay
            )
            * equilibrium
        )

        trajectory[
            time_index
        ] = state

    return trajectory


def main() -> None:

    args = parse_args()

    mode = args.mode

    target = (
        DATA_ROOT
        / (
            "gbb_connectivity_"
            "D13_rbf_"
            f"{mode}"
        )
    )

    if target.exists():
        raise FileExistsError(
            f"Refusing to overwrite {target}"
        )

    ground_truth_dir = (
        target
        / "ground_truth"
    )

    ground_truth_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    with np.load(
        SOURCE_GT,
        allow_pickle=False,
    ) as source_truth:

        kernels = np.asarray(
            source_truth[
                "hrf_kernels"
            ],
            dtype=np.float64,
        )

        amplitude = np.asarray(
            source_truth[
                "hrf_amplitude"
            ],
            dtype=np.float64,
        ).reshape(-1)

    (
        coefficients,
        templates,
    ) = make_coefficients(
        mode
    )

    local_gain = np.zeros(
        (
            NUM_NODES,
            NUM_NODES,
        ),
        dtype=np.float64,
    )

    if mode == "positive":

        for (
            source,
            target_node,
            gain,
            _,
        ) in EDGES:

            local_gain[
                target_node,
                source,
            ] = gain

    np.savez_compressed(
        ground_truth_dir
        / "mechanistic_ground_truth.npz",

        tau_seconds=np.full(
            NUM_NODES,
            TAU_VALUE,
            dtype=np.float64,
        ),

        intrinsic_drive=np.zeros(
            NUM_NODES,
            dtype=np.float64,
        ),

        stimulus_gain=np.ones(
            NUM_NODES,
            dtype=np.float64,
        ),

        hrf_kernels=kernels,

        hrf_amplitude=amplitude,

        rbf_connectivity_coefficients=(
            coefficients
        ),

        rbf_centers=CENTERS,

        rbf_sigma=np.asarray(
            SIGMA,
            dtype=np.float64,
        ),

        rbf_local_gain=local_gain,

        rbf_templates_normalized=(
            templates
        ),
    )

    np.save(
        ground_truth_dir
        / "rbf_connectivity_coefficients.npy",
        coefficients,
    )

    with (
        ground_truth_dir
        / "rbf_connectivity_edges.csv"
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
                "local_gain",
                "template_id",
                *[
                    f"coefficient_{i}"
                    for i in range(
                        NUM_BASIS
                    )
                ],
            ]
        )

        if mode == "positive":

            for (
                source,
                target_node,
                gain,
                template_id,
            ) in EDGES:

                writer.writerow(
                    [
                        source + 1,
                        target_node + 1,
                        gain,
                        template_id,
                        *coefficients[
                            target_node,
                            source,
                            :,
                        ].tolist(),
                    ]
                )

    manifest = {
        "name":
            (
                "D13_GBB_RBF_"
                f"{mode}"
            ),

        "description":
            (
                "D13 explicit nonlinear "
                "anchored-RBF directed "
                "interaction benchmark."
            ),

        "config":
            {
                "d13_rbf":
                    True,

                "d13_null":
                    mode == "null",

                "neural_integration":
                    "cfc_exponential",

                "neural_dt":
                    DT,

                "tr":
                    TR,

                "n_timepoints":
                    N_SCANS,

                "neural_steps":
                    NEURAL_STEPS,

                "num_nodes":
                    NUM_NODES,

                "num_true_edges":
                    (
                        0
                        if mode == "null"
                        else len(
                            EDGES
                        )
                    ),

                "rbf_num_basis":
                    NUM_BASIS,

                "rbf_grid_min":
                    float(
                        CENTERS[0]
                    ),

                "rbf_grid_max":
                    float(
                        CENTERS[-1]
                    ),

                "rbf_sigma":
                    SIGMA,

                "function_eval_min":
                    EVAL_MIN,

                "function_eval_max":
                    EVAL_MAX,

                "block_steps":
                    BLOCK_STEPS,

                "stimulus_levels":
                    STIMULUS_LEVELS.tolist(),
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

    source_min = +np.inf
    source_max = -np.inf

    run_count = 0

    for subject_index in range(
        NUM_SUBJECTS
    ):

        subject_name = (
            f"synthetic_subject_"
            f"{subject_index + 1:03d}"
        )

        nifti_dir = (
            target
            / subject_name
            / "NifTi"
        )

        nifti_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for source_node in range(
            NUM_NODES
        ):

            (
                scalar_stimulus,
                sensory,
            ) = make_stimulus(
                subject_index,
                source_node,
            )

            latent = rollout(
                sensory,
                coefficients,
            )

            source_min = min(
                source_min,
                float(
                    np.min(
                        latent[
                            :,
                            source_node,
                        ]
                    )
                ),
            )

            source_max = max(
                source_max,
                float(
                    np.max(
                        latent[
                            :,
                            source_node,
                        ]
                    )
                ),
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
                        tr=TR,
                        dt=DT,
                        n_scans=N_SCANS,
                    )[0]
                    .cpu()
                    .numpy()
                )

            destination = (
                nifti_dir
                / (
                    f"run_source_"
                    f"{source_node + 1:02d}_"
                    "ground_truth.npz"
                )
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

            run_count += 1

    print()
    print("=" * 80)
    print("D13 DATASET GENERATED")
    print("=" * 80)

    print(
        "Mode:",
        mode,
    )

    print(
        "Dataset:",
        target,
    )

    print(
        "Runs:",
        run_count,
    )

    print(
        "True edges:",
        (
            0
            if mode == "null"
            else len(
                EDGES
            )
        ),
    )

    print(
        "Stimulated source-state range:",
        source_min,
        source_max,
    )

    if (
        source_min > EVAL_MIN
        or source_max < EVAL_MAX
    ):
        raise RuntimeError(
            "Stimulus did not cover "
            "the full D13 function-evaluation "
            "range."
        )

    print()
    print("VALIDATION: PASS")


if __name__ == "__main__":
    main()