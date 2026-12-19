from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import numpy as np

NOISE_KEYS = (
    "noise_temporal_ar",
    "noise_spatial_measurement",
    "noise_global_signal",
    "noise_drift",
    "noise_physiological",
    "noise_motion",
)

FULL_WEIGHTS = {
    "white": 0.45,
    "ar1": 0.45,
    "global": 0.30,
    "drift": 0.30,
    "physio": 0.20,
    "motion": 0.20,
}

MODE_COMPONENTS = {
    "white": {
        "white": 1.0,
    },
    "ar1": {
        "ar1": 1.0,
    },
    "lowfreq": {
        "global": 1.0,
        "drift": 1.0,
    },
    "physio": {
        "physio": 1.0,
    },
    "motion": {
        "motion": 1.0,
    },
    "full": FULL_WEIGHTS,
}

MODE_LABELS = {
    "white": "D10A_white",
    "ar1": "D10B_ar1",
    "lowfreq": "D10C_lowfreq",
    "physio": "D10D_physio",
    "motion": "D10E_motion",
    "full": "D10F_full",
}


def temporal_center(x):
    """
    Remove each node's temporal mean.

    This keeps D10 as a measurement-noise experiment rather than
    introducing arbitrary node-specific constant offsets that directly
    mimic intrinsic drive.
    """
    return x - np.mean(
        x,
        axis=0,
        keepdims=True,
    )


def rms(x):
    return float(
        np.sqrt(
            np.mean(
                np.asarray(
                    x,
                    dtype=np.float64,
                )
                ** 2
            )
        )
    )


def unit_component(x):
    x = temporal_center(
        np.asarray(
            x,
            dtype=np.float64,
        )
    )

    s = rms(x)

    if s < 1e-12:
        return np.zeros_like(x)

    return x / s


def make_ar1(
    rng,
    n_time,
    n_nodes,
    phi,
):
    innovations = rng.standard_normal(
        (
            n_time,
            n_nodes,
        )
    )

    x = np.zeros_like(
        innovations
    )

    x[0] = innovations[0]

    innovation_scale = np.sqrt(
        max(
            1.0 - phi ** 2,
            1e-12,
        )
    )

    for t in range(
        1,
        n_time,
    ):
        x[t] = (
            phi * x[t - 1]
            + innovation_scale
            * innovations[t]
        )

    return unit_component(x)


def make_components(
    shape,
    seed,
):
    n_time, n_nodes = shape

    rng = np.random.default_rng(
        seed
    )

    # Independent regional measurement noise.
    white = unit_component(
        rng.standard_normal(
            shape
        )
    )

    # Temporally autocorrelated noise.
    ar1 = make_ar1(
        rng,
        n_time,
        n_nodes,
        phi=0.55,
    )

    # Slowly varying common/global nuisance.
    global_base = make_ar1(
        rng,
        n_time,
        1,
        phi=0.95,
    )

    global_loadings = rng.uniform(
        0.8,
        1.2,
        size=(
            1,
            n_nodes,
        ),
    )

    global_signal = unit_component(
        global_base
        * global_loadings
    )

    # Very-low-frequency drift.
    u = np.linspace(
        -1.0,
        1.0,
        n_time,
    )[:, None]

    c1 = rng.normal(
        0.0,
        1.0,
        size=(
            1,
            n_nodes,
        ),
    )

    c2 = rng.normal(
        0.0,
        0.7,
        size=(
            1,
            n_nodes,
        ),
    )

    phase = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=(
            1,
            n_nodes,
        ),
    )

    slow_wave = np.sin(
        2.0 * np.pi
        * 0.75
        * np.linspace(
            0.0,
            1.0,
            n_time,
        )[:, None]
        + phase
    )

    drift = unit_component(
        c1 * u
        + c2
        * (
            u ** 2
            - np.mean(
                u ** 2
            )
        )
        + 0.4
        * slow_wave
    )

    # Aliased periodic physiological-like components.
    sample = np.arange(
        n_time,
        dtype=np.float64,
    )[:, None]

    phase1 = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=(
            1,
            n_nodes,
        ),
    )

    phase2 = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=(
            1,
            n_nodes,
        ),
    )

    physiological = unit_component(
        np.sin(
            2.0 * np.pi
            * 0.17
            * sample
            + phase1
        )
        + 0.65
        * np.sin(
            2.0 * np.pi
            * 0.31
            * sample
            + phase2
        )
    )

    # Sparse motion-like transients.
    motion = np.zeros(
        shape,
        dtype=np.float64,
    )

    event_mask = (
        rng.random(
            n_time
        )
        < 0.02
    )

    # Guarantee at least one transient in a 160-TR run.
    if not np.any(event_mask):
        event_mask[
            rng.integers(
                0,
                n_time,
            )
        ] = True

    event_indices = np.flatnonzero(
        event_mask
    )

    for event in event_indices:
        amplitude = rng.standard_t(
            df=3.0
        )

        node_pattern = rng.normal(
            1.0,
            0.30,
            size=n_nodes,
        )

        motion[event] += (
            amplitude
            * node_pattern
        )

        if event + 1 < n_time:
            motion[event + 1] += (
                0.50
                * amplitude
                * node_pattern
            )

        if event + 2 < n_time:
            motion[event + 2] += (
                0.20
                * amplitude
                * node_pattern
            )

    motion = unit_component(
        motion
    )

    return {
        "white":
            white,

        "ar1":
            ar1,

        "global":
            global_signal,

        "drift":
            drift,

        "physio":
            physiological,

        "motion":
            motion,
    }


def stable_npz_seed(
    base_seed,
    relative_path,
):
    crc = zlib.crc32(
        str(
            relative_path
        ).encode(
            "utf-8"
        )
    )

    return int(
        (
            base_seed
            + crc
        )
        % (2 ** 32)
    )


def make_noise(
    components,
    mode,
    target_noise_rms,
):
    weights = MODE_COMPONENTS[
        mode
    ]

    raw_parts = {}

    raw_total = None

    for component_name, weight in weights.items():

        part = (
            float(weight)
            * components[
                component_name
            ]
        )

        raw_parts[
            component_name
        ] = part

        if raw_total is None:
            raw_total = part.copy()
        else:
            raw_total += part

    current_rms = rms(
        raw_total
    )

    if current_rms <= 0.0:
        raise RuntimeError(
            "Generated noise has zero RMS."
        )

    scale = (
        target_noise_rms
        / current_rms
    )

    scaled_parts = {
        name:
            value * scale

        for name, value
        in raw_parts.items()
    }

    total = sum(
        scaled_parts.values()
    )

    return (
        total,
        scaled_parts,
    )


def write_npz_atomic(
    path,
    arrays,
):
    temp = path.with_name(
        path.stem
        + ".tmp.npz"
    )

    np.savez_compressed(
        temp,
        **arrays,
    )

    temp.replace(
        path
    )


def clone_dataset(
    base,
    target,
    mode,
    level,
    reference_noise_fraction,
    noise_seed,
    replicate,
    overwrite=False,
):

    if target.exists():

        if not overwrite:
            raise FileExistsError(
                f"Target already exists: {target}"
            )

        shutil.rmtree(
            target
        )

    print()
    print(
        "=" * 90
    )

    print(
        "Creating:",
        target.name,
    )

    print(
        "Mode:",
        mode,
    )

    print(
        "Level:",
        level,
    )

    print(
        "Target NRR:",
        reference_noise_fraction
        * level,
    )

    print(
        "=" * 90
    )

    shutil.copytree(
        base,
        target,
        ignore=shutil.ignore_patterns(
            "D9_generator_matched",
            "D10_generator_matched",
            "results*",
            "recovery*",
        ),
    )

    target_npzs = sorted(
        target.glob(
            "synthetic_subject_*/"
            "NifTi/"
            "*_ground_truth.npz"
        )
    )

    if not target_npzs:
        raise FileNotFoundError(
            "No ground-truth NPZ files "
            "were found in cloned dataset."
        )

    run_records = []

    component_sds = {
        key: []
        for key in NOISE_KEYS
    }

    for target_npz in target_npzs:

        relative_path = (
            target_npz.relative_to(
                target
            )
        )

        base_npz = (
            base
            / relative_path
        )

        if not base_npz.exists():
            raise FileNotFoundError(
                base_npz
            )

        with np.load(
            base_npz,
            allow_pickle=False,
        ) as z:

            arrays = {
                key: z[key].copy()
                for key in z.files
            }

        clean = np.asarray(
            arrays[
                "noiseless_fmri"
            ],
            dtype=np.float64,
        )

        clean_dynamic = temporal_center(
            clean
        )

        clean_rms = rms(
            clean_dynamic
        )

        if clean_rms <= 0.0:
            raise RuntimeError(
                f"Clean signal RMS is zero: "
                f"{base_npz}"
            )

        npz_seed = stable_npz_seed(
            noise_seed,
            relative_path,
        )

        components = make_components(
            clean.shape,
            npz_seed,
        )

        target_noise_rms = (
            reference_noise_fraction
            * float(level)
            * clean_rms
        )

        total_noise, parts = (
            make_noise(
                components,
                mode,
                target_noise_rms,
            )
        )

        # Reset all saved nuisance arrays.
        for key in NOISE_KEYS:
            arrays[key] = np.zeros_like(
                clean,
                dtype=np.float32,
            )

        mapping = {
            "white":
                "noise_spatial_measurement",

            "ar1":
                "noise_temporal_ar",

            "global":
                "noise_global_signal",

            "drift":
                "noise_drift",

            "physio":
                "noise_physiological",

            "motion":
                "noise_motion",
        }

        for name, part in parts.items():

            key = mapping[
                name
            ]

            arrays[key] = np.asarray(
                part,
                dtype=np.float32,
            )

        observed = (
            clean
            + total_noise
        )

        original_dtype = arrays[
            "observed_fmri"
        ].dtype

        arrays[
            "observed_fmri"
        ] = observed.astype(
            original_dtype,
            copy=False,
        )

        write_npz_atomic(
            target_npz,
            arrays,
        )

        # --------------------------
        # Immediate validation.
        # --------------------------

        with np.load(
            target_npz,
            allow_pickle=False,
        ) as new_z:

            new_clean = np.asarray(
                new_z[
                    "noiseless_fmri"
                ],
                dtype=np.float64,
            )

            new_observed = np.asarray(
                new_z[
                    "observed_fmri"
                ],
                dtype=np.float64,
            )

            summed_saved_noise = sum(
                np.asarray(
                    new_z[key],
                    dtype=np.float64,
                )

                for key in NOISE_KEYS
            )

            actual_noise = (
                new_observed
                - new_clean
            )

            achieved_rms = rms(
                actual_noise
            )

            achieved_ratio = (
                achieved_rms
                / clean_rms
            )

            expected_ratio = (
                reference_noise_fraction
                * float(level)
            )

            if not np.allclose(
                new_clean,
                clean,
                rtol=0.0,
                atol=0.0,
            ):
                raise RuntimeError(
                    "Noiseless fMRI changed."
                )

            if not np.allclose(
                actual_noise,
                summed_saved_noise,
                rtol=1e-5,
                atol=1e-7,
            ):
                raise RuntimeError(
                    "Saved noise components "
                    "do not sum to observed-clean."
                )

            if not np.isclose(
                achieved_ratio,
                expected_ratio,
                rtol=2e-4,
                atol=1e-7,
            ):
                raise RuntimeError(
                    "Noise ratio mismatch: "
                    f"{achieved_ratio} vs "
                    f"{expected_ratio}"
                )

            # Confirm neural trajectory did not change.
            with np.load(
                base_npz,
                allow_pickle=False,
            ) as old_z:

                if not np.array_equal(
                    new_z[
                        "neural_activity"
                    ],
                    old_z[
                        "neural_activity"
                    ],
                ):
                    raise RuntimeError(
                        "Neural activity changed."
                    )

                if not np.array_equal(
                    new_z[
                        "stimulus_neural_rate"
                    ],
                    old_z[
                        "stimulus_neural_rate"
                    ],
                ):
                    raise RuntimeError(
                        "Stimulus changed."
                    )

            for key in NOISE_KEYS:
                component_sds[
                    key
                ].append(
                    float(
                        np.std(
                            new_z[key]
                        )
                    )
                )

        record = {
            "relative_npz":
                str(
                    relative_path
                ),

            "noise_seed":
                int(
                    npz_seed
                ),

            "clean_dynamic_rms":
                float(
                    clean_rms
                ),

            "noise_rms":
                float(
                    achieved_rms
                ),

            "noise_to_signal_rms":
                float(
                    achieved_ratio
                ),

            "max_abs_noise":
                float(
                    np.max(
                        np.abs(
                            actual_noise
                        )
                    )
                ),
        }

        run_records.append(
            record
        )

        print(
            f"{relative_path}: "
            f"NRR={achieved_ratio:.6f}"
        )

    # --------------------------
    # Metadata
    # --------------------------

    metadata = {
        "benchmark":
            "D10",

        "description":
            (
                "Post-hoc observation-noise "
                "benchmark derived from validated "
                "D7 clean positive-control data."
            ),

        "source_dataset":
            str(
                base
            ),

        "mode":
            mode,

        "mode_label":
            MODE_LABELS[
                mode
            ],

        "replicate":
            int(
                replicate
            ),

        "noise_seed":
            int(
                noise_seed
            ),

        "level_multiplier":
            float(
                level
            ),

        "reference_noise_fraction":
            float(
                reference_noise_fraction
            ),

        "target_noise_to_signal_rms":
            float(
                reference_noise_fraction
                * float(level)
            ),

        "temporal_ar_phi":
            0.55,

        "motion_event_probability_per_tr":
            0.02,

        "full_mixture_weights":
            FULL_WEIGHTS,

        "important_boundary":
            (
                "Noise components are temporally "
                "centered within node. This benchmark "
                "tests observation-noise robustness, "
                "not unknown node-specific constant "
                "baseline offsets."
            ),

        "runs":
            run_records,
    }

    metadata_path = (
        target
        / "D10_noise_benchmark.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------
    # Update copied manifest so
    # D9 logs do not misleadingly
    # claim all observation noise is 0.
    # --------------------------

    manifest_path = (
        target
        / "ground_truth"
        / "ground_truth_manifest.json"
    )

    if manifest_path.exists():

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        config = manifest.setdefault(
            "config",
            {},
        )

        def mean_sd(key):
            values = component_sds[
                key
            ]

            if not values:
                return 0.0

            return float(
                np.mean(
                    values
                )
            )

        config[
            "measurement_noise_sd"
        ] = mean_sd(
            "noise_spatial_measurement"
        )

        config[
            "global_signal_sd"
        ] = mean_sd(
            "noise_global_signal"
        )

        config[
            "drift_sd"
        ] = mean_sd(
            "noise_drift"
        )

        config[
            "physiological_sd"
        ] = mean_sd(
            "noise_physiological"
        )

        config[
            "motion_spike_probability"
        ] = (
            0.02
            if "motion"
            in MODE_COMPONENTS[mode]
            else 0.0
        )

        config[
            "temporal_ar"
        ] = (
            0.55
            if "ar1"
            in MODE_COMPONENTS[mode]
            else 0.0
        )

        config[
            "run_noise_scale_sd_fraction"
        ] = 0.0

        config[
            "voxel_noise_sd"
        ] = 0.0

        config[
            "d10_posthoc_observation_noise"
        ] = True

        manifest[
            "d10_noise_benchmark"
        ] = metadata

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
            ),
            encoding="utf-8",
        )

    print()
    print(
        "VALIDATION: PASS"
    )

    print(
        "Dataset:",
        target
    )

    print(
        "Mean achieved NRR:",
        np.mean(
            [
                r[
                    "noise_to_signal_rms"
                ]
                for r in run_records
            ]
        )
    )


def dataset_name(
    mode,
    replicate,
    level,
):
    level_tag = (
        f"x{int(round(level * 100)):03d}"
    )

    return (
        "gbb_drive_"
        f"{MODE_LABELS[mode]}"
        f"_r{replicate:02d}_"
        f"{level_tag}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--out-parent",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--suite",
        choices=(
            "full_curve",
            "components",
            "all",
        ),
        default="full_curve",
    )

    parser.add_argument(
        "--reference-noise-fraction",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--noise-seed",
        type=int,
        default=1001,
    )

    parser.add_argument(
        "--replicate",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    base = args.base.resolve()

    if not base.exists():
        raise FileNotFoundError(
            base
        )

    out_parent = (
        args.out_parent.resolve()
        if args.out_parent
        is not None
        else base.parent
    )

    jobs = []

    if args.suite in (
        "full_curve",
        "all",
    ):
        for level in (
            0.25,
            0.50,
            1.00,
            2.00,
            4.00,
        ):
            jobs.append(
                (
                    "full",
                    level,
                )
            )

    if args.suite in (
        "components",
        "all",
    ):
        for mode in (
            "white",
            "ar1",
            "lowfreq",
            "physio",
            "motion",
        ):
            jobs.append(
                (
                    mode,
                    1.00,
                )
            )

    for mode, level in jobs:

        target = (
            out_parent
            / dataset_name(
                mode,
                args.replicate,
                level,
            )
        )

        clone_dataset(
            base=base,
            target=target,
            mode=mode,
            level=level,
            reference_noise_fraction=(
                args.reference_noise_fraction
            ),
            noise_seed=args.noise_seed,
            replicate=args.replicate,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()