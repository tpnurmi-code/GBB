"""Metrics for D13 nonlinear RBF interaction recovery."""

from __future__ import annotations

import numpy as np


def anchored_rbf_basis(
    grid: np.ndarray,
    centers: np.ndarray,
    sigma: float,
) -> np.ndarray:

    grid = np.asarray(
        grid,
        dtype=np.float64,
    ).reshape(-1)

    centers = np.asarray(
        centers,
        dtype=np.float64,
    ).reshape(-1)

    phi = np.exp(
        -0.5
        * (
            (
                grid[:, None]
                - centers[None, :]
            )
            / float(sigma)
        ) ** 2
    )

    phi_zero = np.exp(
        -0.5
        * (
            centers
            / float(sigma)
        ) ** 2
    )

    return (
        phi
        - phi_zero[
            None,
            :
        ]
    )


def functions_from_coefficients(
    coefficients: np.ndarray,
    grid: np.ndarray,
    centers: np.ndarray,
    sigma: float,
) -> np.ndarray:

    basis = anchored_rbf_basis(
        grid,
        centers,
        sigma,
    )

    return np.einsum(
        "tsk,gk->tsg",
        np.asarray(
            coefficients,
            dtype=np.float64,
        ),
        basis,
    )


def local_gain_from_coefficients(
    coefficients: np.ndarray,
    centers: np.ndarray,
    sigma: float,
) -> np.ndarray:

    centers = np.asarray(
        centers,
        dtype=np.float64,
    )

    phi_zero = np.exp(
        -0.5
        * (
            centers
            / float(sigma)
        ) ** 2
    )

    derivative = (
        centers
        / (
            float(sigma) ** 2
        )
        * phi_zero
    )

    return np.einsum(
        "tsk,k->ts",
        np.asarray(
            coefficients,
            dtype=np.float64,
        ),
        derivative,
    )


def _pearson(
    x: np.ndarray,
    y: np.ndarray,
) -> float:

    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    y = np.asarray(
        y,
        dtype=np.float64,
    ).reshape(-1)

    if (
        np.std(x) < 1e-15
        or np.std(y) < 1e-15
    ):
        return float("nan")

    return float(
        np.corrcoef(
            x,
            y,
        )[0, 1]
    )


def _ccc(
    x: np.ndarray,
    y: np.ndarray,
) -> float:

    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    y = np.asarray(
        y,
        dtype=np.float64,
    ).reshape(-1)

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
            (
                x - mx
            )
            * (
                y - my
            )
        )
    )

    denominator = (
        vx
        + vy
        + (
            mx - my
        ) ** 2
    )

    if denominator <= 0.0:
        return 1.0

    return float(
        2.0
        * cov
        / denominator
    )


def _auroc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float:

    labels = np.asarray(
        labels,
        dtype=bool,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    positive = scores[
        labels
    ]

    negative = scores[
        ~labels
    ]

    if (
        positive.size == 0
        or negative.size == 0
    ):
        return float("nan")

    comparison = (
        positive[:, None]
        - negative[None, :]
    )

    return float(
        np.mean(
            comparison > 0.0
        )
        + 0.5
        * np.mean(
            comparison == 0.0
        )
    )


def _average_precision(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float:

    labels = np.asarray(
        labels,
        dtype=bool,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    n_positive = int(
        np.sum(labels)
    )

    if n_positive == 0:
        return float("nan")

    order = np.argsort(
        -scores
    )

    ranked = labels[
        order
    ]

    cumulative = np.cumsum(
        ranked
    )

    ranks = np.arange(
        1,
        ranked.size + 1,
    )

    precision = (
        cumulative
        / ranks
    )

    return float(
        np.sum(
            precision[
                ranked
            ]
        )
        / n_positive
    )


def d13_metrics(
    truth_coefficients: np.ndarray,
    learned_coefficients: np.ndarray,
    *,
    grid: np.ndarray,
    centers: np.ndarray,
    sigma: float,
) -> dict[str, float | int | bool]:

    truth_coefficients = np.asarray(
        truth_coefficients,
        dtype=np.float64,
    )

    learned_coefficients = np.asarray(
        learned_coefficients,
        dtype=np.float64,
    )

    num_nodes = (
        truth_coefficients.shape[
            0
        ]
    )

    offdiag = ~np.eye(
        num_nodes,
        dtype=bool,
    )

    truth_functions = (
        functions_from_coefficients(
            truth_coefficients,
            grid,
            centers,
            sigma,
        )
    )

    learned_functions = (
        functions_from_coefficients(
            learned_coefficients,
            grid,
            centers,
            sigma,
        )
    )

    truth_strength = np.sqrt(
        np.mean(
            truth_functions ** 2,
            axis=-1,
        )
    )

    learned_strength = np.sqrt(
        np.mean(
            learned_functions ** 2,
            axis=-1,
        )
    )

    true_edge = (
        truth_strength
        > 1e-12
    ) & offdiag

    num_true = int(
        np.sum(
            true_edge
        )
    )

    if num_true == 0:

        offdiag_functions = (
            learned_functions[
                offdiag
            ]
        )

        offdiag_coefficients = (
            learned_coefficients[
                offdiag
            ]
        )

        offdiag_strength = (
            learned_strength[
                offdiag
            ]
        )

        absolute_functions = np.abs(
            offdiag_functions
        )

        absolute_coefficients = np.abs(
            offdiag_coefficients
        )

        return {
            "null_truth":
                True,

            "num_true_edges":
                0,

            "function_rmse":
                float(
                    np.sqrt(
                        np.mean(
                            offdiag_functions
                            ** 2
                        )
                    )
                ),

            "function_mae":
                float(
                    np.mean(
                        absolute_functions
                    )
                ),

            "function_max_abs":
                float(
                    np.max(
                        absolute_functions
                    )
                ),

            "edge_function_rms_max":
                float(
                    np.max(
                        offdiag_strength
                    )
                ),

            "coefficient_rmse":
                float(
                    np.sqrt(
                        np.mean(
                            offdiag_coefficients
                            ** 2
                        )
                    )
                ),

            "coefficient_max_abs":
                float(
                    np.max(
                        absolute_coefficients
                    )
                ),

            "count_edge_rms_gt_1e_2":
                int(
                    np.sum(
                        offdiag_strength
                        > 1e-2
                    )
                ),

            "count_edge_rms_gt_1e_3":
                int(
                    np.sum(
                        offdiag_strength
                        > 1e-3
                    )
                ),

            "count_edge_rms_gt_1e_4":
                int(
                    np.sum(
                        offdiag_strength
                        > 1e-4
                    )
                ),
        }

    labels = true_edge[
        offdiag
    ]

    scores = learned_strength[
        offdiag
    ]

    k = num_true

    order = np.argsort(
        -scores
    )

    top_k = order[
        :k
    ]

    precision_at_k = float(
        np.mean(
            labels[
                top_k
            ]
        )
    )

    recall_at_k = float(
        np.sum(
            labels[
                top_k
            ]
        )
        / num_true
    )

    true_edge_functions = (
        truth_functions[
            true_edge
        ]
    )

    learned_edge_functions = (
        learned_functions[
            true_edge
        ]
    )

    true_flat = (
        true_edge_functions
        .reshape(-1)
    )

    learned_flat = (
        learned_edge_functions
        .reshape(-1)
    )

    slope, intercept = np.polyfit(
        true_flat,
        learned_flat,
        1,
    )

    truth_gain = (
        local_gain_from_coefficients(
            truth_coefficients,
            centers,
            sigma,
        )[
            true_edge
        ]
    )

    learned_gain = (
        local_gain_from_coefficients(
            learned_coefficients,
            centers,
            sigma,
        )[
            true_edge
        ]
    )

    gain_slope, gain_intercept = (
        np.polyfit(
            truth_gain,
            learned_gain,
            1,
        )
    )

    per_edge_r = []

    for truth_function, learned_function in zip(
        true_edge_functions,
        learned_edge_functions,
        strict=True,
    ):

        per_edge_r.append(
            _pearson(
                truth_function,
                learned_function,
            )
        )

    nonedge = (
        offdiag
        & ~true_edge
    )

    reverse_leakage = []

    target_indices, source_indices = (
        np.nonzero(
            true_edge
        )
    )

    for target, source in zip(
        target_indices,
        source_indices,
        strict=True,
    ):

        reverse_leakage.append(
            learned_strength[
                source,
                target,
            ]
        )

    coefficient_error = (
        learned_coefficients[
            true_edge
        ]
        - truth_coefficients[
            true_edge
        ]
    )

    return {
        "null_truth":
            False,

        "num_true_edges":
            num_true,

        "auroc":
            _auroc(
                labels,
                scores,
            ),

        "auprc":
            _average_precision(
                labels,
                scores,
            ),

        "precision_at_k":
            precision_at_k,

        "recall_at_k":
            recall_at_k,

        "k":
            k,

        "edge_function_pearson_r":
            _pearson(
                true_flat,
                learned_flat,
            ),

        "edge_function_slope":
            float(
                slope
            ),

        "edge_function_intercept":
            float(
                intercept
            ),

        "edge_function_ccc":
            _ccc(
                true_flat,
                learned_flat,
            ),

        "edge_function_rmse":
            float(
                np.sqrt(
                    np.mean(
                        (
                            learned_flat
                            - true_flat
                        ) ** 2
                    )
                )
            ),

        "mean_edge_function_r":
            float(
                np.nanmean(
                    per_edge_r
                )
            ),

        "min_edge_function_r":
            float(
                np.nanmin(
                    per_edge_r
                )
            ),

        "edge_strength_pearson_r":
            _pearson(
                truth_strength[
                    true_edge
                ],
                learned_strength[
                    true_edge
                ],
            ),

        "local_gain_pearson_r":
            _pearson(
                truth_gain,
                learned_gain,
            ),

        "local_gain_slope":
            float(
                gain_slope
            ),

        "local_gain_intercept":
            float(
                gain_intercept
            ),

        "orientation_sign_accuracy":
            float(
                np.mean(
                    np.sign(
                        truth_gain
                    )
                    ==
                    np.sign(
                        learned_gain
                    )
                )
            ),

        "coefficient_rmse_true_edges":
            float(
                np.sqrt(
                    np.mean(
                        coefficient_error
                        ** 2
                    )
                )
            ),

        "nonedge_function_rms":
            float(
                np.sqrt(
                    np.mean(
                        learned_functions[
                            nonedge
                        ]
                        ** 2
                    )
                )
            ),

        "mean_reverse_edge_function_rms":
            float(
                np.mean(
                    reverse_leakage
                )
            ),
    }