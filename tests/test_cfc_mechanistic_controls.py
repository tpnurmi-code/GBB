from __future__ import annotations

import torch

from gbb.config import config
from gbb.config.schemas import CfcConfig
from gbb.models.cfc import CfCLayer


def _set_common(
    monkeypatch,
) -> None:

    monkeypatch.setattr(
        config,
        "CFC_FIX_TAU_TO_CONSTANT",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIXED_TAU_VALUE",
        2.933333333333333,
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


def test_fixed_tau_is_exact_and_frozen(
    monkeypatch,
) -> None:

    _set_common(
        monkeypatch
    )

    monkeypatch.setattr(
        config,
        "CFC_DISABLE_NODE_BIAS",
        False,
    )

    monkeypatch.setattr(
        config,
        "CFC_USE_EXPLICIT_NODE_DRIVE",
        False,
    )

    layer = CfCLayer(
        input_size=4,
        hidden_size=4,
        num_nodes=3,
    )

    x = torch.randn(
        2,
        3,
        4,
    )

    h = torch.randn(
        2,
        3,
        4,
    )

    _, tau = layer(
        x,
        h,
        2.5,
    )

    expected = torch.full_like(
        tau,
        2.933333333333333,
    )

    assert torch.allclose(
        tau,
        expected,
        atol=1e-6,
        rtol=0.0,
    )

    assert not any(
        parameter.requires_grad
        for parameter
        in layer.tau_system.parameters()
    )

    assert layer.node_bias.requires_grad

    assert layer.node_drive_raw is None


def test_no_bias_explicit_node_drive(
    monkeypatch,
) -> None:

    _set_common(
        monkeypatch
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

    layer = CfCLayer(
        input_size=4,
        hidden_size=4,
        num_nodes=3,
    )

    assert not (
        layer.node_bias.requires_grad
    )

    assert torch.allclose(
        layer.node_bias,
        torch.zeros_like(
            layer.node_bias
        ),
    )

    assert (
        layer.node_drive_raw
        is not None
    )

    assert (
        layer.node_drive_raw
        .requires_grad
    )

    with torch.no_grad():
        layer.node_drive_raw.copy_(
            torch.tensor(
                [
                    -0.4,
                    0.0,
                    0.4,
                ]
            )
        )

    drive = (
        layer.get_intrinsic_drive()
    )

    expected = torch.tanh(
        torch.tensor(
            [
                -0.4,
                0.0,
                0.4,
            ]
        )
    )

    assert torch.allclose(
        drive,
        expected,
    )


def test_fixed_gate_is_exactly_one_and_frozen(
    monkeypatch,
) -> None:

    _set_common(
        monkeypatch
    )

    monkeypatch.setattr(
        config,
        "CFC_FIX_GATE_TO_ONE",
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_DISABLE_NODE_BIAS",
        False,
    )

    monkeypatch.setattr(
        config,
        "CFC_USE_EXPLICIT_NODE_DRIVE",
        False,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT",
        False,
    )

    layer = CfCLayer(
        input_size=4,
        hidden_size=4,
        num_nodes=3,
    )

    x = torch.randn(
        2,
        3,
        4,
    )

    h = torch.randn(
        2,
        3,
        4,
    )

    layer(
        x,
        h,
        2.5,
    )

    assert torch.allclose(
        layer.last_gate,
        torch.ones_like(
            layer.last_gate
        ),
    )

    assert not any(
        parameter.requires_grad
        for parameter
        in layer.g_gate.parameters()
    )



def test_fixed_intrinsic_drive_is_exact_and_frozen(
    monkeypatch,
) -> None:

    _set_common(
        monkeypatch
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
        True,
    )

    monkeypatch.setattr(
        config,
        "CFC_FIXED_INTRINSIC_DRIVE_VALUE",
        0.2,
    )

    layer = CfCLayer(
        input_size=4,
        hidden_size=4,
        num_nodes=3,
    )

    expected = torch.full(
        (3,),
        0.2,
    )

    assert torch.allclose(
        layer.get_intrinsic_drive(),
        expected,
        atol=1e-6,
        rtol=0.0,
    )

    assert (
        layer.node_drive_raw
        is not None
    )

    assert not (
        layer.node_drive_raw
        .requires_grad
    )


def test_mechanistic_cfc_defaults_match_validated_policy() -> None:

    cfg = CfcConfig()

    assert not (
        cfg.use_extractor_context_in_drive
    )

    assert (
        cfg.initial_hidden_from_context
    )

    assert (
        cfg.fix_gate_to_one
    )