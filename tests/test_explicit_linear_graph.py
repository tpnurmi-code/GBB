import torch

from gbb.models.kan import (
    ExplicitLinearGraphLayer,
)


def test_explicit_linear_direction():

    layer = ExplicitLinearGraphLayer(
        num_nodes=3,
        init_scale=0.0,
    )

    with torch.no_grad():

        layer.raw_weight.zero_()

        # Source node 0 -> target node 1.
        layer.raw_weight[
            1,
            0,
        ] = 0.5

    state = torch.tensor(
        [
            [
                2.0,
                0.0,
                0.0,
            ]
        ]
    )

    output = layer(
        state
    )

    expected = torch.tensor(
        [
            [
                0.0,
                1.0,
                0.0,
            ]
        ]
    )

    torch.testing.assert_close(
        output,
        expected,
    )


def test_explicit_linear_diagonal_is_masked():

    layer = ExplicitLinearGraphLayer(
        num_nodes=3,
        init_scale=0.0,
    )

    with torch.no_grad():

        layer.raw_weight.fill_(
            0.0
        )

        layer.raw_weight[
            0,
            0,
        ] = 100.0

    realized = (
        layer.weight
    )

    assert (
        torch.count_nonzero(
            torch.diag(
                realized
            )
        )
        .item()
        == 0
    )
