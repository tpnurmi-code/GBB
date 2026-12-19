"""D9 generator-matched intrinsic-drive positive control."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

LATENT_KEYS = (
    "neural_activity",
    "latent_neural_activity",
    "latent_activity",
    "activity",
)

NOISELESS_KEYS = (
    "noiseless_fmri",
    "fmri_noiseless",
    "noiseless_observation",
)

OBSERVED_KEYS = (
    "observed_fmri",
    "fmri_observed",
    "observed",
)

DIRECT_SENSORY_KEYS = (
    "sensory_input",
    "sensory_drive",
)

STIMULUS_KEYS = (
    "stimulus_neural_rate",
    "stimulus",
    "neural_stimulus",
    "stimulus_neural",
)


@dataclass
class RunData:
    path: Path
    subject: str

    latent: torch.Tensor
    sensory: torch.Tensor

    noiseless_fmri: torch.Tensor
    observed_fmri: torch.Tensor | None


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--stage",
        choices=(
            "latent",
            "noiseless_fmri",
            "observed_fmri",
        ),
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.03,
    )

    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--parity-tol",
        type=float,
        default=5e-7,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


# ============================================================
# GENERATOR PREFLIGHT
# ============================================================


def manifest_config(
    data: Path,
):

    path = (
        data
        / "ground_truth"
        / "ground_truth_manifest.json"
    )

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    config = payload.get(
        "config"
    )

    if not isinstance(
        config,
        dict,
    ):

        raise RuntimeError(
            f"No config dictionary in {path}"
        )

    return config


def require_close(
    config,
    key,
    expected,
):

    if key not in config:

        raise RuntimeError(
            "Required generator field "
            f"{key!r} is absent from manifest."
        )

    actual = float(
        config[key]
    )

    if not np.isclose(
        actual,
        expected,
        atol=1e-12,
        rtol=0.0,
    ):

        raise RuntimeError(
            f"D9 requires {key}={expected}, "
            f"found {actual}"
        )


def preflight(
    data: Path,
):

    config = manifest_config(
        data
    )


    # D9 is intentionally the zero-recurrence,
    # zero-neural-noise positive control.
    require_close(
        config,
        "network_strength_scale",
        0.0,
    )

    require_close(
        config,
        "neural_noise_sd",
        0.0,
    )


    if (
        "initial_state_sd"
        in config
    ):

        require_close(
            config,
            "initial_state_sd",
            0.0,
        )


    if (
        "hemodynamic_heterogeneity_scale"
        in config
    ):

        require_close(
            config,
            "hemodynamic_heterogeneity_scale",
            0.0,
        )


    normalization = str(
        config.get(
            "observation_normalization",
            "",
        )
    ).lower()


    if (
        normalization
        != "none"
    ):

        raise RuntimeError(
            "D9 requires "
            "observation_normalization='none'; "
            "manifest reports "
            f"{normalization!r}"
        )


    print()
    print(
        "GENERATOR PREFLIGHT: PASS"
    )

    for key in [
        "n_timepoints",
        "tr",
        "neural_dt",
        "response_kind",
        "network_strength_scale",
        "hemodynamic_heterogeneity_scale",
        "initial_state_sd",
        "neural_noise_sd",
        "observation_normalization",
    ]:

        if key in config:

            print(
                f"{key}:",
                config[key],
            )


    return config


# ============================================================
# NPZ HELPERS
# ============================================================


def load_required(
    npz,
    names: Iterable[str],
    label: str,
):

    for name in names:

        if name in npz.files:

            return (
                name,
                np.asarray(
                    npz[name]
                ),
            )


    raise KeyError(
        f"Could not find {label}. "
        f"Tried {tuple(names)}. "
        f"Available keys: {npz.files}"
    )


def load_optional(
    npz,
    names: Iterable[str],
):

    for name in names:

        if name in npz.files:

            return (
                name,
                np.asarray(
                    npz[name]
                ),
            )


    return (
        None,
        None,
    )


def time_nodes(
    array,
    n_nodes,
    label,
):

    array = np.asarray(
        array,
        dtype=np.float64,
    )


    if array.ndim != 2:

        raise ValueError(
            f"{label} must be 2-D, "
            f"got {array.shape}"
        )


    if (
        array.shape[1]
        == n_nodes
    ):

        return array


    if (
        array.shape[0]
        == n_nodes
    ):

        return array.T


    raise ValueError(
        f"Cannot orient {label}="
        f"{array.shape} with "
        f"n_nodes={n_nodes}"
    )


def scalar_stimulus(
    array,
    neural_steps,
):

    array = np.asarray(
        array,
        dtype=np.float64,
    )


    if array.ndim == 1:

        result = array

    elif (
        array.ndim == 2
        and
        1 in array.shape
    ):

        result = array.reshape(-1)

    else:

        raise ValueError(
            "Expected scalar neural-resolution "
            "stimulus. Got "
            f"{array.shape}. "
            "If the NPZ contains direct "
            "node-wise sensory input, add its "
            "key to DIRECT_SENSORY_KEYS."
        )


    if (
        result.shape[0]
        != neural_steps
    ):

        raise ValueError(
            "Stimulus has "
            f"{result.shape[0]} neural steps; "
            "latent trajectory has "
            f"{neural_steps}"
        )


    return result


def subject_from_path(
    path,
):

    for parent in path.parents:

        if parent.name.startswith(
            "synthetic_subject_"
        ):

            return parent.name


    return (
        path
        .parent
        .parent
        .name
    )


# ============================================================
# LOAD EXACT RUN-LEVEL GROUND TRUTH
# ============================================================


def load_runs(
    data,
    *,
    n_nodes,
    sensory_mask,
    stimulus_gain,
    device,
):

    paths = sorted(
        data.glob(
            "synthetic_subject_*/"
            "NifTi/"
            "*_ground_truth.npz"
        )
    )


    if not paths:

        paths = sorted(
            data.rglob(
                "*_ground_truth.npz"
            )
        )


    if not paths:

        raise FileNotFoundError(
            "No run-level "
            "*_ground_truth.npz files "
            f"under {data}"
        )


    runs = []

    reported_keys = False


    for path in paths:

        with np.load(
            path,
            allow_pickle=False,
        ) as npz:

            if not reported_keys:

                print()
                print(
                    "First run NPZ keys:"
                )

                print(
                    npz.files
                )

                reported_keys = True


            (
                latent_key,
                latent_raw,
            ) = load_required(
                npz,
                LATENT_KEYS,
                "latent neural activity",
            )


            (
                noiseless_key,
                noiseless_raw,
            ) = load_required(
                npz,
                NOISELESS_KEYS,
                "noiseless fMRI",
            )


            (
                observed_key,
                observed_raw,
            ) = load_optional(
                npz,
                OBSERVED_KEYS,
            )


            latent_np = time_nodes(
                latent_raw,
                n_nodes,
                latent_key,
            )


            noiseless_np = time_nodes(
                noiseless_raw,
                n_nodes,
                noiseless_key,
            )


            observed_np = (
                None
                if observed_raw is None
                else time_nodes(
                    observed_raw,
                    n_nodes,
                    str(
                        observed_key
                    ),
                )
            )


            # Prefer a directly saved sensory
            # drive if the generator exports it.
            (
                direct_key,
                direct_raw,
            ) = load_optional(
                npz,
                DIRECT_SENSORY_KEYS,
            )


            if (
                direct_raw
                is not None
            ):

                sensory_np = time_nodes(
                    direct_raw,
                    n_nodes,
                    str(
                        direct_key
                    ),
                )


                if (
                    sensory_np.shape[0]
                    != latent_np.shape[0]
                ):

                    raise ValueError(
                        "Direct sensory trajectory "
                        "and latent trajectory differ "
                        "in length."
                    )


                stimulus_source = str(
                    direct_key
                )


            else:

                (
                    stim_key,
                    stim_raw,
                ) = load_required(
                    npz,
                    STIMULUS_KEYS,
                    "stimulus",
                )


                scalar = scalar_stimulus(
                    stim_raw,
                    latent_np.shape[0],
                )


                sensory_np = (
                    scalar[:, None,] * stimulus_gain[None, :]
                )


                stimulus_source = str(
                    stim_key
                )


        runs.append(
            RunData(
                path=path,
                subject=subject_from_path(
                    path
                ),
                latent=torch.as_tensor(
                    latent_np,
                    dtype=torch.float64,
                    device=device,
                ),
                sensory=torch.as_tensor(
                    sensory_np,
                    dtype=torch.float64,
                    device=device,
                ),
                noiseless_fmri=torch.as_tensor(
                    noiseless_np,
                    dtype=torch.float64,
                    device=device,
                ),
                observed_fmri=(
                    None
                    if observed_np is None
                    else torch.as_tensor(
                        observed_np,
                        dtype=torch.float64,
                        device=device,
                    )
                ),
            )
        )


        if len(runs) == 1:

            print()
            print(
                "Latent key:",
                latent_key,
                latent_np.shape,
            )

            print(
                "Noiseless key:",
                noiseless_key,
                noiseless_np.shape,
            )

            print(
                "Stimulus source:",
                stimulus_source,
                sensory_np.shape,
            )

            if (
                observed_np
                is not None
            ):

                print(
                    "Observed key:",
                    observed_key,
                    observed_np.shape,
                )


    return runs


# ============================================================
# FIXED SUBJECT SPLIT
# ============================================================


def split_runs(
    runs,
    split_seed,
):

    subjects = sorted(
        {
            run.subject
            for run in runs
        }
    )


    if len(subjects) < 3:

        raise RuntimeError(
            "D9 requires at least "
            "3 subjects."
        )


    rng = np.random.default_rng(
        split_seed
    )


    permutation = rng.permutation(
        len(subjects)
    )


    shuffled = (
        np.asarray(
            subjects,
            dtype=object,
        )[
            permutation
        ]
        .tolist()
    )


    n_test = max(
        1,
        int(
            round(
                0.25
                * len(subjects)
            )
        ),
    )


    n_test = min(
        n_test,
        len(subjects) - 1,
    )


    test_subjects = set(
        shuffled[
            :n_test
        ]
    )


    train = [
        run
        for run in runs
        if run.subject
        not in test_subjects
    ]


    test = [
        run
        for run in runs
        if run.subject
        in test_subjects
    ]


    print()
    print(
        "Train subjects:",
        sorted(
            {
                x.subject
                for x in train
            }
        ),
    )

    print(
        "Test subjects:",
        sorted(
            {
                x.subject
                for x in test
            }
        ),
    )

    print(
        "Train/test runs:",
        len(train),
        "/",
        len(test),
    )


    return (
        train,
        test,
    )


# ============================================================
# EXACT GENERATOR-MATCHED NEURAL DYNAMICS
# ============================================================


def rollout_exact(
    drive,
    initial_state,
    sensory,
    tau,
    dt,
):

    """
    drive:         (N,)
    initial_state: (B,N)
    sensory:       (B,T,N)
    tau:           (N,)
    """

    state = initial_state

    states = [
        state
    ]


    alpha = (
        float(dt)
        / tau
    )


    for t in range(
        1,
        sensory.shape[1],
    ):

        # Exact parameter placement:
        #
        # equilibrium =
        # tanh(d + sensory_input)
        #
        # recurrence and neural noise are
        # zero in this positive control.

        equilibrium = torch.tanh(
            drive[
                None,
                :
            ]
            +
            sensory[
                :,
                t,
                :
            ]
        )


        state = (
            state
            +
            alpha[
                None,
                :
            ]
            *
            (
                equilibrium
                - state
            )
        )


        state = torch.clamp(
            state,
            -2.5,
            2.5,
        )


        states.append(
            state
        )


    return torch.stack(
        states,
        dim=1,
    )


# ============================================================
# EXACT FIXED HAEMODYNAMIC OBSERVATION
# ============================================================


def observe_exact(
    latent,
    kernels,
    amplitude,
    *,
    tr,
    dt,
    n_scans,
):

    """
    Match synthetic observe_fmri():

      neural trajectory
          -> causal convolution
          -> true amplitude
          -> sample at fMRI TR

    No learned observation parameters.
    """


    if latent.ndim != 3:

        raise ValueError(
            "latent must have shape "
            "(B,T,N)"
        )


    (
        _batch,
        steps,
        nodes,
    ) = latent.shape


    if (
        kernels.shape[0]
        != nodes
    ):

        raise ValueError(
            "Kernel/node mismatch."
        )


    # B,T,N -> B,N,T
    x = (
        latent
        .permute(
            0,
            2,
            1,
        )
        .contiguous()
    )


    kernel_size = int(
        kernels.shape[1]
    )


    # torch conv1d is cross-correlation,
    # so reverse the causal kernel.
    weight = (
        torch.flip(
            kernels,
            dims=(-1,),
        )
        .unsqueeze(1)
    )


    padded = F.pad(
        x,
        (
            kernel_size - 1,
            0,
        ),
    )


    convolved = F.conv1d(
        padded,
        weight,
        groups=nodes,
    )


    convolved = (
        convolved
        *
        amplitude[
            None,
            :,
            None,
        ]
    )


    # B,N,T -> B,T,N
    convolved = (
        convolved
        .permute(
            0,
            2,
            1,
        )
        .contiguous()
    )


    indices = torch.round(
        torch.arange(
            n_scans,
            dtype=torch.float64,
            device=latent.device,
        )
        *
        float(tr)
        /
        float(dt)
    ).long()


    indices = torch.clamp(
        indices,
        0,
        steps - 1,
    )


    return convolved.index_select(
        1,
        indices,
    )


# ============================================================
# BATCH RUNS
# ============================================================


def stack_runs(
    runs,
):

    latent = torch.stack(
        [
            run.latent
            for run in runs
        ],
        dim=0,
    )


    sensory = torch.stack(
        [
            run.sensory
            for run in runs
        ],
        dim=0,
    )


    noiseless = torch.stack(
        [
            run.noiseless_fmri
            for run in runs
        ],
        dim=0,
    )


    if all(
        run.observed_fmri
        is not None
        for run in runs
    ):

        observed = torch.stack(
            [
                run.observed_fmri
                for run in runs
            ],
            dim=0,
        )

    else:

        observed = None


    return (
        latent,
        sensory,
        noiseless,
        observed,
    )


# ============================================================
# FORWARD FOR EACH D9 STAGE
# ============================================================


def predict_stage(
    drive,
    *,
    latent_truth,
    sensory,
    tau,
    kernels,
    amplitude,
    tr,
    dt,
    stage,
    observed_truth,
):

    predicted_latent = (
        rollout_exact(
            drive,
            latent_truth[
                :,
                0,
                :
            ],
            sensory,
            tau,
            dt,
        )
    )


    if (
        stage
        == "latent"
    ):

        return (
            predicted_latent,
            latent_truth,
        )


    if (
        observed_truth
        is None
    ):

        raise RuntimeError(
            f"No target for {stage}"
        )


    predicted_fmri = (
        observe_exact(
            predicted_latent,
            kernels,
            amplitude,
            tr=tr,
            dt=dt,
            n_scans=(
                observed_truth
                .shape[1]
            ),
        )
    )


    return (
        predicted_fmri,
        observed_truth,
    )


# ============================================================
# METRICS
# ============================================================


def normalized_mse(
    prediction,
    target,
):

    scale = (
        torch.mean(
            target.square()
        )
        .detach()
        .clamp_min(
            1e-12
        )
    )


    return (
        torch.mean(
            (
                prediction
                - target
            ).square()
        )
        / scale
    )


def concordance(
    x,
    y,
):

    mx = float(
        np.mean(x)
    )

    my = float(
        np.mean(y)
    )

    vx = float(
        np.var(x)
    )

    vy = float(
        np.var(y)
    )

    cov = float(
        np.mean(
            (x - mx)
            * (y - my)
        )
    )


    return (
        2.0
        * cov
        /
        (
            vx
            + vy
            + (mx - my) ** 2
        )
    )


def recovery_metrics(
    truth,
    learned,
):

    (
        slope,
        intercept,
    ) = np.polyfit(
        truth,
        learned,
        1,
    )


    return {
        "pearson_r":
            float(
                pearsonr(
                    truth,
                    learned,
                ).statistic
            ),

        "spearman_rho":
            float(
                spearmanr(
                    truth,
                    learned,
                ).statistic
            ),

        "mae":
            float(
                np.mean(
                    np.abs(
                        learned
                        - truth
                    )
                )
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        (
                            learned
                            - truth
                        ) ** 2
                    )
                )
            ),

        "regression_slope":
            float(
                slope
            ),

        "regression_intercept":
            float(
                intercept
            ),

        "lin_ccc":
            float(
                concordance(
                    truth,
                    learned,
                )
            ),

        "sign_accuracy":
            float(
                np.mean(
                    np.sign(
                        truth
                    )
                    ==
                    np.sign(
                        learned
                    )
                )
            ),
    }


# ============================================================
# D9-0: ORACLE FORWARD-PARITY CHECK
# ============================================================


def parity_check(
    runs,
    truth_drive,
    tau,
    kernels,
    amplitude,
    *,
    tr,
    dt,
    tol,
):

    (
        latent,
        sensory,
        noiseless,
        _,
    ) = stack_runs(
        runs
    )


    with torch.no_grad():

        predicted_latent = (
            rollout_exact(
                truth_drive,
                latent[
                    :,
                    0,
                    :
                ],
                sensory,
                tau,
                dt,
            )
        )


        predicted_fmri = (
            observe_exact(
                predicted_latent,
                kernels,
                amplitude,
                tr=tr,
                dt=dt,
                n_scans=(
                    noiseless
                    .shape[1]
                ),
            )
        )


    latent_error = float(
        torch.max(
            torch.abs(
                predicted_latent
                - latent
            )
        ).cpu()
    )


    fmri_error = float(
        torch.max(
            torch.abs(
                predicted_fmri
                - noiseless
            )
        ).cpu()
    )


    print()
    print(
        "D9-0 ORACLE PARITY"
    )

    print(
        "Oracle latent max abs error:",
        latent_error,
    )

    print(
        "Oracle noiseless-fMRI "
        "max abs error:",
        fmri_error,
    )


    if (
        latent_error
        > tol
    ):

        raise RuntimeError(
            "D9-0 FAILED at neural "
            "dynamics level. "
            "DO NOT TRAIN D9."
        )


    if (
        fmri_error
        > tol
    ):

        raise RuntimeError(
            "D9-0 FAILED at observation "
            "level. Neural parity passed, "
            "but observation parity did not. "
            "DO NOT TRAIN D9."
        )


    print(
        "D9-0 generator parity: PASS"
    )


# ============================================================
# MAIN
# ============================================================


def main():

    args = parse_args()


    data = (
        args.data
        .expanduser()
        .resolve()
    )


    output = (
        args.output
        .expanduser()
        .resolve()
    )


    output.mkdir(
        parents=True,
        exist_ok=True,
    )


    prefix = (
        f"D9_{args.stage}_"
        f"seed{args.seed:02d}"
    )


    json_path = (
        output
        / (
            prefix
            + "_summary.json"
        )
    )


    if (
        json_path.exists()
        and
        not args.overwrite
    ):

        raise FileExistsError(
            "Refusing to overwrite "
            f"{json_path}"
        )


    torch.manual_seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )


    device = torch.device(
        args.device
    )


    # --------------------------------------------------------
    # Actual dataset configuration
    # --------------------------------------------------------

    config = preflight(
        data
    )


    tr = float(
        config["tr"]
    )

    dt = float(
        config["neural_dt"]
    )


    # --------------------------------------------------------
    # Exact group-level generator parameters
    # --------------------------------------------------------

    group_path = (
        data
        / "ground_truth"
        / "mechanistic_ground_truth.npz"
    )


    with np.load(
        group_path,
        allow_pickle=False,
    ) as gt:

        required = [
            "intrinsic_drive",
            "tau_seconds",
            "stimulus_gain",
            "sensory_nodes",
            "hrf_kernels",
            "hrf_amplitude",
        ]


        missing = [
            name
            for name in required
            if name
            not in gt.files
        ]


        if missing:

            raise KeyError(
                "Missing group ground-truth "
                f"arrays: {missing}. "
                f"Keys: {gt.files}"
            )


        truth_drive_np = (
            np.asarray(
                gt[
                    "intrinsic_drive"
                ],
                dtype=np.float64,
            )
            .reshape(-1)
        )


        tau_np = (
            np.asarray(
                gt[
                    "tau_seconds"
                ],
                dtype=np.float64,
            )
            .reshape(-1)
        )


        stimulus_gain_np = (
            np.asarray(
                gt[
                    "stimulus_gain"
                ],
                dtype=np.float64,
            )
            .reshape(-1)
        )


        sensory_mask_np = (
            np.asarray(
                gt[
                    "sensory_nodes"
                ],
                dtype=np.float64,
            )
            .reshape(-1)
        )


        kernels_np = np.asarray(
            gt[
                "hrf_kernels"
            ],
            dtype=np.float64,
        )


        amplitude_np = (
            np.asarray(
                gt[
                    "hrf_amplitude"
                ],
                dtype=np.float64,
            )
            .reshape(-1)
        )


    n_nodes = int(
        truth_drive_np.size
    )


    if not np.allclose(
        tau_np,
        tau_np[0],
        atol=1e-12,
        rtol=0.0,
    ):

        raise RuntimeError(
            "D9 expects fixed tau."
        )


    if not np.allclose(
        stimulus_gain_np,
        1.0,
        atol=1e-12,
        rtol=0.0,
    ):

        raise RuntimeError(
            "D9 expects stimulus gain=1."
        )


    print()
    print(
        "Ground-truth nodes:",
        n_nodes,
    )

    print(
        "Ground-truth tau:",
        tau_np[0],
    )

    print(
        "Ground-truth drive:",
        truth_drive_np,
    )


    truth_drive = torch.as_tensor(
        truth_drive_np,
        dtype=torch.float64,
        device=device,
    )


    tau = torch.as_tensor(
        tau_np,
        dtype=torch.float64,
        device=device,
    )


    kernels = torch.as_tensor(
        kernels_np,
        dtype=torch.float64,
        device=device,
    )


    amplitude = torch.as_tensor(
        amplitude_np,
        dtype=torch.float64,
        device=device,
    )


    # --------------------------------------------------------
    # Full neural-resolution run data
    # --------------------------------------------------------

    runs = load_runs(
        data,
        n_nodes=n_nodes,
        sensory_mask=(
            sensory_mask_np
        ),
        stimulus_gain=(
            stimulus_gain_np
        ),
        device=device,
    )


    (
        train_runs,
        test_runs,
    ) = split_runs(
        runs,
        args.split_seed,
    )


    # --------------------------------------------------------
    # D9-0 is mandatory.
    # --------------------------------------------------------

    parity_check(
        runs,
        truth_drive,
        tau,
        kernels,
        amplitude,
        tr=tr,
        dt=dt,
        tol=args.parity_tol,
    )


    (
        train_latent,
        train_sensory,
        train_noiseless,
        train_observed,
    ) = stack_runs(
        train_runs
    )


    (
        test_latent,
        test_sensory,
        test_noiseless,
        test_observed,
    ) = stack_runs(
        test_runs
    )


    if (
        args.stage
        == "latent"
    ):

        train_target = (
            train_latent
        )

        test_target = (
            test_latent
        )


    elif (
        args.stage
        == "noiseless_fmri"
    ):

        train_target = (
            train_noiseless
        )

        test_target = (
            test_noiseless
        )


    else:

        if (
            train_observed is None
            or
            test_observed is None
        ):

            raise RuntimeError(
                "observed_fmri requested, "
                "but run-level observed "
                "trajectory is absent."
            )


        train_target = (
            train_observed
        )

        test_target = (
            test_observed
        )


    # --------------------------------------------------------
    # ONLY trainable quantity in D9:
    #
    # intrinsic drive d_i itself.
    #
    # Do NOT put another tanh around the parameter.
    # The generator already uses d inside tanh(d + u).
    # --------------------------------------------------------

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        args.seed
    )


    init = (
        0.05
        *
        torch.randn(
            n_nodes,
            generator=generator,
            dtype=torch.float64,
        )
    )


    drive = torch.nn.Parameter(
        init.to(
            device
        )
    )


    def train_prediction():

        target_for_forward = (
            None
            if args.stage
            == "latent"
            else train_target
        )


        return predict_stage(
            drive,
            latent_truth=(
                train_latent
            ),
            sensory=(
                train_sensory
            ),
            tau=tau,
            kernels=kernels,
            amplitude=amplitude,
            tr=tr,
            dt=dt,
            stage=args.stage,
            observed_truth=(
                target_for_forward
            ),
        )


    # --------------------------------------------------------
    # Adam
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        [
            drive
        ],
        lr=args.lr,
    )


    for step in range(
        args.steps
    ):

        optimizer.zero_grad(
            set_to_none=True
        )


        (
            prediction,
            target,
        ) = train_prediction()


        loss = normalized_mse(
            prediction,
            target,
        )


        loss.backward()

        optimizer.step()


        # Generator profile restricts d to [-1,1].
        with torch.no_grad():

            drive.clamp_(
                -1.0,
                1.0,
            )


        if (
            step == 0
            or
            (step + 1) % 100
            == 0
            or
            step + 1
            == args.steps
        ):

            raw_mse = float(
                torch.mean(
                    (
                        prediction
                        - target
                    ).square()
                )
                .detach()
                .cpu()
            )


            print(
                f"Adam "
                f"{step + 1:4d}/"
                f"{args.steps} "
                f"normalized_loss="
                f"{float(loss.detach().cpu()):.6e} "
                f"raw_mse="
                f"{raw_mse:.6e}"
            )


    # --------------------------------------------------------
    # LBFGS polish
    # --------------------------------------------------------

    if (
        args.lbfgs_steps
        > 0
    ):

        lbfgs = (
            torch.optim.LBFGS(
                [
                    drive
                ],
                lr=0.5,
                max_iter=(
                    args.lbfgs_steps
                ),
                tolerance_grad=(
                    1e-12
                ),
                tolerance_change=(
                    1e-14
                ),
                line_search_fn=(
                    "strong_wolfe"
                ),
            )
        )


        def closure():

            lbfgs.zero_grad(
                set_to_none=True
            )

            (
                prediction,
                target,
            ) = train_prediction()


            loss = normalized_mse(
                prediction,
                target,
            )


            loss.backward()

            return loss


        final_loss = (
            lbfgs.step(
                closure
            )
        )


        with torch.no_grad():

            drive.clamp_(
                -1.0,
                1.0,
            )


        print(
            "LBFGS returned loss:",
            float(
                final_loss
                .detach()
                .cpu()
            ),
        )


    # --------------------------------------------------------
    # Final train/test evaluation
    # --------------------------------------------------------

    def evaluate(
        latent_truth,
        sensory,
        target,
    ):

        target_for_forward = (
            None
            if args.stage
            == "latent"
            else target
        )


        with torch.no_grad():

            (
                prediction,
                actual,
            ) = predict_stage(
                drive,
                latent_truth=(
                    latent_truth
                ),
                sensory=sensory,
                tau=tau,
                kernels=kernels,
                amplitude=(
                    amplitude
                ),
                tr=tr,
                dt=dt,
                stage=args.stage,
                observed_truth=(
                    target_for_forward
                ),
            )


        return float(
            torch.mean(
                (
                    prediction
                    - actual
                ).square()
            )
            .cpu()
        )


    train_mse = evaluate(
        train_latent,
        train_sensory,
        train_target,
    )


    test_mse = evaluate(
        test_latent,
        test_sensory,
        test_target,
    )


    learned_np = (
        drive
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )


    metrics = recovery_metrics(
        truth_drive_np,
        learned_np,
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    summary = {
        "stage":
            args.stage,

        "seed":
            args.seed,

        "split_seed":
            args.split_seed,

        "train_subjects":
            sorted(
                {
                    run.subject
                    for run
                    in train_runs
                }
            ),

        "test_subjects":
            sorted(
                {
                    run.subject
                    for run
                    in test_runs
                }
            ),

        "train_mse":
            train_mse,

        "test_mse":
            test_mse,

        "recovery":
            metrics,

        "truth_drive":
            truth_drive_np.tolist(),

        "learned_drive":
            learned_np.tolist(),
    }


    np.save(
        output
        / (
            prefix
            + "_intrinsic_drive.npy"
        ),
        learned_np,
    )


    pd.DataFrame(
        {
            "node":
                np.arange(
                    n_nodes
                ),

            "truth_drive":
                truth_drive_np,

            "learned_drive":
                learned_np,
        }
    ).to_csv(
        output
        / (
            prefix
            + "_drive.csv"
        ),
        index=False,
    )


    torch.save(
        {
            "stage":
                args.stage,

            "seed":
                args.seed,

            "split_seed":
                args.split_seed,

            "intrinsic_drive":
                drive
                .detach()
                .cpu(),
        },
        output
        / (
            prefix
            + ".pth"
        ),
    )


    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


    print()
    print("=" * 80)
    print("D9 RESULT")
    print("=" * 80)

    print(
        "Stage:",
        args.stage,
    )

    print(
        "Seed:",
        args.seed,
    )

    print(
        "Train MSE:",
        train_mse,
    )

    print(
        "Test MSE:",
        test_mse,
    )


    for (
        key,
        value,
    ) in metrics.items():

        print(
            f"{key}:",
            value,
        )


    print(
        "Learned drive:",
        learned_np,
    )

    print(
        "Saved:",
        json_path,
    )


    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )