from __future__ import annotations

import numpy as np
import torch

from gbb.scripts.d14_joint_recovery import (
    atomic_torch_save,
    convergence_diagnostics,
    convergence_is_stable,
    rms_change,
)


def test_rms_change_known_values() -> None:
    current = np.asarray([1.0, 3.0])
    previous = np.asarray([1.0, 1.0])

    expected = np.sqrt((0.0**2 + 2.0**2) / 2.0)

    assert np.isclose(
        rms_change(current, previous),
        expected,
    )


def test_convergence_diagnostics_are_ground_truth_blind() -> None:
    previous = {
        "tau": np.asarray([2.0, 3.0]),
        "drive": np.asarray([0.1, -0.1]),
        "functions": np.zeros((2, 2, 3)),
    }
    current = {
        "tau": np.asarray([2.0001, 3.0001]),
        "drive": np.asarray([0.10001, -0.09999]),
        "functions": np.full((2, 2, 3), 1e-5),
    }

    diagnostics = convergence_diagnostics(
        current,
        previous,
        current_loss=0.995,
        previous_loss=1.0,
    )

    assert np.isclose(
        diagnostics["loss_relative_change"],
        0.005,
    )
    assert np.isclose(
        diagnostics["tau_rms_change"],
        1e-4,
    )
    assert np.isclose(
        diagnostics["drive_rms_change"],
        1e-5,
    )
    assert np.isclose(
        diagnostics["function_rms_change"],
        1e-5,
    )


def test_convergence_stability_requires_every_threshold() -> None:
    diagnostics = {
        "loss_relative_change": 1e-3,
        "tau_rms_change": 1e-4,
        "drive_rms_change": 1e-5,
        "function_rms_change": 1e-5,
    }

    assert convergence_is_stable(
        diagnostics,
        loss_relative_threshold=5e-3,
        tau_rms_threshold=5e-4,
        drive_rms_threshold=5e-5,
        function_rms_threshold=5e-5,
    )

    diagnostics["function_rms_change"] = 6e-5

    assert not convergence_is_stable(
        diagnostics,
        loss_relative_threshold=5e-3,
        tau_rms_threshold=5e-4,
        drive_rms_threshold=5e-5,
        function_rms_threshold=5e-5,
    )


def test_atomic_torch_save_replaces_checkpoint(tmp_path) -> None:
    path = tmp_path / "checkpoint.pt"

    atomic_torch_save(
        {"step": 500, "value": torch.tensor([1.0])},
        path,
    )
    first = torch.load(
        path,
        weights_only=False,
    )

    atomic_torch_save(
        {"step": 1000, "value": torch.tensor([2.0])},
        path,
    )
    second = torch.load(
        path,
        weights_only=False,
    )

    assert first["step"] == 500
    assert second["step"] == 1000
    torch.testing.assert_close(
        second["value"],
        torch.tensor([2.0]),
    )
    assert not (tmp_path / "checkpoint.pt.tmp").exists()
