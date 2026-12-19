import torch

from gbb.models.kan import (
    ExplicitRBFGraphLayer,
)


def test_explicit_rbf_zero_state_zero_message():

    layer = ExplicitRBFGraphLayer(
        num_nodes=3,
        num_basis=5,
        grid_min=-0.8,
        grid_max=0.8,
        sigma=0.30,
        init_scale=0.1,
    )

    state = torch.zeros(
        2,
        3,
    )

    output = layer(
        state
    )

    torch.testing.assert_close(
        output,
        torch.zeros_like(
            output
        ),
        atol=1e-7,
        rtol=0.0,
    )


def test_explicit_rbf_direction():

    layer = ExplicitRBFGraphLayer(
        num_nodes=3,
        num_basis=3,
        grid_min=-1.0,
        grid_max=1.0,
        sigma=0.5,
        init_scale=0.0,
    )

    with torch.no_grad():

        layer.raw_coeff.zero_()

        # Source 0 -> target 1.
        # Use the +1-centered RBF only.
        layer.raw_coeff[
            1,
            0,
            2,
        ] = 0.5

    state = torch.tensor(
        [
            [
                0.5,
                0.0,
                0.0,
            ]
        ]
    )

    output = layer(
        state
    )

    phi_state = torch.exp(
        torch.tensor(
            -0.5
            * (
                (
                    0.5
                    - 1.0
                )
                / 0.5
            ) ** 2
        )
    )

    phi_zero = torch.exp(
        torch.tensor(
            -0.5
            * (
                (
                    0.0
                    - 1.0
                )
                / 0.5
            ) ** 2
        )
    )

    expected_value = (
        0.5
        * (
            phi_state
            - phi_zero
        )
    )

    expected = torch.tensor(
        [
            [
                0.0,
                float(expected_value),
                0.0,
            ]
        ]
    )

    torch.testing.assert_close(
        output,
        expected,
    )


def test_explicit_rbf_diagonal_is_masked():

    layer = ExplicitRBFGraphLayer(
        num_nodes=3,
        init_scale=0.0,
    )

    with torch.no_grad():

        layer.raw_coeff.zero_()

        layer.raw_coeff[
            0,
            0,
            :,
        ] = 100.0

    realized = (
        layer.coefficients
    )

    assert (
        torch.count_nonzero(
            realized[
                0,
                0,
                :,
            ]
        )
        .item()
        == 0
    )


def test_mesocort_exposes_explicit_rbf_api():

    from gbb.models.mesocort_gbb import (
        MesocortGBB,
    )

    assert callable(
        getattr(
            MesocortGBB,
            "forward_explicit_rbf_sequence",
            None,
        )
    )

    assert isinstance(
        getattr(
            MesocortGBB,
            "explicit_rbf_coefficients",
            None,
        ),
        property,
    )

    assert isinstance(
        getattr(
            MesocortGBB,
            "explicit_rbf_local_gain",
            None,
        ),
        property,
    )

    # Make sure the D12 API was not displaced
    # by the D13 insertion.
    assert isinstance(
        getattr(
            MesocortGBB,
            "explicit_connectivity",
            None,
        ),
        property,
    )
