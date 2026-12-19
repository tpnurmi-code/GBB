from __future__ import annotations

import torch

from gbb.config import config
from gbb.models.cfc import CfCLayer


def _joint_config(
    monkeypatch,
) -> None:

    monkeypatch.setattr(
        config,
        "CFC_FIX_GATE_TO_ONE",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIX_TAU_TO_CONSTANT",
        False,
    )

    monkeypatch.setattr(
        config,
        "CFC_USE_EXPLICIT_NODE_TAU",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_EXPLICIT_NODE_TAU_INIT",
        3.0,
    )

    monkeypatch.setattr(
        config,
        "TAU_MIN_PHYS",
        1.5,
    )

    monkeypatch.setattr(
        config,
        "TAU_MAX_PHYS",
        4.5,
    )

    monkeypatch.setattr(
        config,
        "TAU_BOUND_MODE",
        "sigmoid",
    )

    monkeypatch.setattr(
        config,
        "CFC_DISABLE_NODE_BIAS",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_USE_EXPLICIT_NODE_DRIVE",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT",
        False,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIXED_INTRINSIC_DRIVE_VALUE",
        0.0,
    )

    monkeypatch.setattr(
        config,
        "CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION",
        True,
    )


def test_explicit_node_tau_exact(
    monkeypatch,
) -> None:

    _joint_config(
        monkeypatch
    )

    layer = CfCLayer(
        input_size=2,
        hidden_size=2,
        num_nodes=3,
    )

    truth = torch.tensor(
        [
            1.8,
            3.0,
            4.2,
        ]
    )

    with torch.no_grad():

        layer.node_tau_raw.copy_(
            layer._tau_to_raw(
                truth
            )
        )

    learned = (
        layer.get_tau_values()
    )

    torch.testing.assert_close(
        learned,
        truth,
        atol=1e-6,
        rtol=0.0,
    )


def test_explicit_tau_controls_protected_decay(
    monkeypatch,
) -> None:

    _joint_config(
        monkeypatch
    )

    layer = CfCLayer(
        input_size=2,
        hidden_size=2,
        num_nodes=2,
    )

    tau = torch.tensor(
        [
            2.0,
            4.0,
        ]
    )

    drive = torch.tensor(
        [
            0.10,
            -0.10,
        ]
    )

    with torch.no_grad():

        layer.node_tau_raw.copy_(
            layer._tau_to_raw(
                tau
            )
        )

        layer.node_drive_raw.copy_(
            torch.atanh(
                drive
            )
        )

    x = torch.zeros(
        1,
        2,
        2,
    )

    x[
        :,
        :,
        0,
    ] = 0.30

    h0 = torch.zeros(
        1,
        2,
        2,
    )

    dt = 0.1

    h1, _ = layer(
        x,
        h0,
        dt,
    )

    equilibrium = torch.tanh(
        torch.tensor(
            [
                0.30 + 0.10,
                0.30 - 0.10,
            ]
        )
    )

    expected = (
        (
            1.0
            - torch.exp(
                -dt / tau
            )
        )
        * equilibrium
    )

    torch.testing.assert_close(
        h1[
            0,
            :,
            0,
        ],
        expected,
        atol=1e-6,
        rtol=0.0,
    )


def test_explicit_tau_bypasses_legacy_tau_system(
    monkeypatch,
) -> None:

    _joint_config(
        monkeypatch
    )

    layer = CfCLayer(
        input_size=2,
        hidden_size=2,
        num_nodes=3,
    )

    assert (
        layer.node_tau_raw
        is not None
    )

    assert (
        layer.node_tau_raw
        .requires_grad
    )

    assert not any(
        parameter.requires_grad
        for parameter
        in layer.tau_system.parameters()
    )