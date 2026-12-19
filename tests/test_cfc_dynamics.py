import numpy as np
import torch

from gbb.analysis.cfc_dynamics import (
    _CfCDynamicsHook,
    _correlation_summary,
)
from gbb.models.cfc import CfCLayer


def test_cfc_dynamics_hook_matches_retention_formula() -> None:

    torch.manual_seed(0)

    layer = CfCLayer(
        input_size=4,
        hidden_size=4,
        num_nodes=3,
    )

    hook = _CfCDynamicsHook(
        num_nodes=3
    )

    handle = (
        layer
        .register_forward_hook(
            hook
        )
    )

    x = torch.randn(
        2,
        3,
        4,
    )

    h_prev = torch.randn(
        2,
        3,
        4,
    )

    dt = 2.5

    try:
        _h_final, tau = layer(
            x,
            h_prev,
            dt,
        )

    finally:
        handle.remove()

    gate = (
        layer.last_gate
        .detach()
    )

    decay = torch.exp(
        -dt
        / tau.detach()
        .clamp_min(
            1e-4
        )
    )

    retention = (
        1.0
        - gate
        * (
            1.0
            - decay
        )
    )

    expected_tau = (
        tau.detach()
        .squeeze(-1)
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    expected_gate = (
        gate
        .mean(dim=-1)
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    expected_retention = (
        retention
        .mean(dim=-1)
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    assert np.allclose(
        hook.dynamic_tau.mean(),
        expected_tau,
    )

    assert np.allclose(
        hook.gate.mean(),
        expected_gate,
    )

    assert np.allclose(
        hook.retention.mean(),
        expected_retention,
    )

    assert hook.mean_dt == dt



def test_correlation_summary_constant_truth_returns_none() -> None:
    # Conceptually constant, but with a tiny floating-point
    # perturbation that defeats an exact std == 0 comparison.
    truth = np.full(
        18,
        2.9,
        dtype=np.float64,
    )

    truth[0] += 1e-15

    estimate = np.linspace(
        2.0,
        4.0,
        18,
    )

    summary = _correlation_summary(
        truth,
        estimate,
    )

    assert summary == {
        "pearson_r": None,
        "spearman_rho": None,
    }


def test_correlation_summary_nonconstant_inputs_are_finite() -> None:
    truth = np.asarray(
        [
            1.0,
            2.0,
            3.0,
        ],
        dtype=np.float64,
    )

    estimate = np.asarray(
        [
            1.1,
            1.9,
            3.2,
        ],
        dtype=np.float64,
    )

    summary = _correlation_summary(
        truth,
        estimate,
    )

    assert summary[
        "pearson_r"
    ] is not None

    assert summary[
        "spearman_rho"
    ] is not None

    assert np.isfinite(
        summary[
            "pearson_r"
        ]
    )

    assert np.isfinite(
        summary[
            "spearman_rho"
        ]
    )
