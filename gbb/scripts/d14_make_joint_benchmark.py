"""Generate D14 joint tau + drive + nonlinear interaction benchmark."""

from __future__ import annotations

import argparse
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


SOURCE = Path(
    r"G:\Projects\AI\data"
    r"\gbb_connectivity_D13_rbf_positive"
)

DATA_ROOT = Path(
    r"G:\Projects\AI\data"
)


TAU_TRUTH = np.asarray(
    [
        1.85,
        4.15,
        2.55,
        3.80,
        2.10,
        3.35,
        2.90,
        1.70,
        4.30,
        2.40,
        3.60,
        2.25,
        4.00,
        2.70,
        3.20,
        1.95,
        4.25,
        3.05,
    ],
    dtype=np.float64,
)


DRIVE_TRUTH = np.asarray(
    [
        +0.12,
        -0.22,
        +0.14,
        +0.10,
        -0.14,
        -0.20,
        -0.24,
        -0.12,
        +0.22,
        -0.10,
        +0.18,
        +0.16,
        +0.20,
        +0.24,
        -0.18,
        +0.08,
        -0.16,
        -0.08,
    ],
    dtype=np.float64,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "positive",
            "network_null",
            "drive_null",
            "tau_flat",
        ],
        default="positive",
    )

    return parser.parse_args()


def recurrent_message(
    state,
    coefficients,
    centers,
    sigma,
):

    basis = anchored_rbf_basis(
        state,
        centers,
        sigma,
    )

    return np.einsum(
        "tsk,sk->t",
        coefficients,
        basis,
    )


def rollout(
    sensory,
    tau,
    drive,
    coefficients,
    centers,
    sigma,
    *,
    dt,
):

    num_steps, num_nodes = (
        sensory.shape
    )

    state = np.zeros(
        num_nodes,
        dtype=np.float64,
    )

    trajectory = np.zeros(
        (
            num_steps,
            num_nodes,
        ),
        dtype=np.float64,
    )

    trajectory[0] = state

    decay = np.exp(
        -float(dt)
        / tau
    )

    for time_index in range(
        1,
        num_steps,
    ):

        recurrent = (
            recurrent_message(
                state,
                coefficients,
                centers,
                sigma,
            )
        )

        equilibrium = np.tanh(
            sensory[
                time_index
            ]
            + drive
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


def main():

    args = parse_args()

    source_gt_path = (
        SOURCE
        / "ground_truth"
        / "mechanistic_ground_truth.npz"
    )

    source_manifest_path = (
        SOURCE
        / "ground_truth"
        / "ground_truth_manifest.json"
    )

    source_manifest = json.loads(
        source_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    source_cfg = (
        source_manifest[
            "config"
        ]
    )

    dt = float(
        source_cfg[
            "neural_dt"
        ]
    )

    tr = float(
        source_cfg[
            "tr"
        ]
    )

    n_scans = int(
        source_cfg[
            "n_timepoints"
        ]
    )

    with np.load(
        source_gt_path,
        allow_pickle=False,
    ) as gt:

        coefficients = np.asarray(
            gt[
                "rbf_connectivity_coefficients"
            ],
            dtype=np.float64,
        )

        centers = np.asarray(
            gt[
                "rbf_centers"
            ],
            dtype=np.float64,
        )

        sigma = float(
            np.asarray(
                gt[
                    "rbf_sigma"
                ]
            ).reshape(-1)[0]
        )

        kernels = np.asarray(
            gt[
                "hrf_kernels"
            ],
            dtype=np.float64,
        )

        amplitude = np.asarray(
            gt[
                "hrf_amplitude"
            ],
            dtype=np.float64,
        ).reshape(-1)

        stimulus_gain = np.asarray(
            gt[
                "stimulus_gain"
            ],
            dtype=np.float64,
        ).reshape(-1)

    tau = TAU_TRUTH.copy()
    drive = DRIVE_TRUTH.copy()
    coeff = coefficients.copy()

    if args.mode == "network_null":
        coeff.fill(
            0.0
        )

    elif args.mode == "drive_null":
        drive.fill(
            0.0
        )

    elif args.mode == "tau_flat":
        tau.fill(
            3.0
        )

    target = (
        DATA_ROOT
        / (
            "gbb_joint_D14_"
            f"{args.mode}"
        )
    )

    if target.exists():
        raise FileExistsError(
            f"Refusing to overwrite {target}"
        )

    gt_dir = (
        target
        / "ground_truth"
    )

    gt_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    np.savez_compressed(
        gt_dir
        / "mechanistic_ground_truth.npz",

        tau_seconds=tau,
        intrinsic_drive=drive,
        stimulus_gain=stimulus_gain,

        rbf_connectivity_coefficients=coeff,
        rbf_centers=centers,
        rbf_sigma=np.asarray(
            sigma,
            dtype=np.float64,
        ),

        hrf_kernels=kernels,
        hrf_amplitude=amplitude,
    )

    manifest = {
        "name":
            (
                "D14_joint_"
                f"{args.mode}"
            ),

        "description":
            (
                "Joint matched recovery of "
                "node tau, intrinsic drive, "
                "and nonlinear directed "
                "RBF interactions."
            ),

        "config":
            {
                "d14_joint":
                    True,

                "mode":
                    args.mode,

                "neural_integration":
                    "cfc_exponential",

                "neural_dt":
                    dt,

                "tr":
                    tr,

                "n_timepoints":
                    n_scans,

                "num_nodes":
                    int(
                        tau.size
                    ),

                "function_eval_min":
                    -0.85,

                "function_eval_max":
                    +0.85,
            },
    }

    (
        gt_dir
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

    latent_min = +np.inf
    latent_max = -np.inf

    source_runs = sorted(
        SOURCE.glob(
            "synthetic_subject_*/"
            "NifTi/"
            "*_ground_truth.npz"
        )
    )

    if not source_runs:
        raise RuntimeError(
            "No D13 source runs found."
        )

    for source_path in source_runs:

        relative = (
            source_path
            .relative_to(
                SOURCE
            )
        )

        destination = (
            target
            / relative
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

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

            stimulus = np.asarray(
                run[
                    "stimulus_neural_rate"
                ],
                dtype=np.float64,
            )

        latent = rollout(
            sensory,
            tau,
            drive,
            coeff,
            centers,
            sigma,
            dt=dt,
        )

        latent_min = min(
            latent_min,
            float(
                latent.min()
            ),
        )

        latent_max = max(
            latent_max,
            float(
                latent.max()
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
                    tr=tr,
                    dt=dt,
                    n_scans=n_scans,
                )[0]
                .cpu()
                .numpy()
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
                stimulus.astype(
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
    print("D14 JOINT DATASET GENERATED")
    print("=" * 80)

    print(
        "Mode:",
        args.mode,
    )

    print(
        "Target:",
        target,
    )

    print(
        "Runs:",
        len(
            source_runs
        ),
    )

    print(
        "Tau range:",
        float(
            tau.min()
        ),
        float(
            tau.max()
        ),
    )

    print(
        "Drive range:",
        float(
            drive.min()
        ),
        float(
            drive.max()
        ),
    )

    print(
        "Latent range:",
        latent_min,
        latent_max,
    )

    print(
        "corr(tau, drive):",
        float(
            np.corrcoef(
                tau,
                drive,
            )[0, 1]
        )
        if np.std(drive) > 0
        else float("nan"),
    )

    print()
    print("D14 GENERATION: PASS")


if __name__ == "__main__":
    main()