import pytest
import torch

from headrouter.routing import (
    compute_selectivity,
    gaussian_route,
    select_tokens,
    weighted_token_importance,
)


def test_compute_selectivity_matches_entropy_extremes():
    attention = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25],
            [1.00, 0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )

    selectivity = compute_selectivity(attention)

    torch.testing.assert_close(selectivity, torch.tensor([0.0, 1.0]), atol=1e-6, rtol=0.0)


def test_gaussian_route_prefers_center_nearest_selectivity_spread():
    attention = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25],
            [1.00, 0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )
    profiles = {
        "semantic": torch.tensor([1.0, 0.0]),
        "uniform": torch.tensor([0.5, 0.5]),
        "acoustic": torch.tensor([0.0, 1.0]),
    }
    centers = {"semantic": 0.0, "uniform": 0.25, "acoustic": 0.5}

    result = gaussian_route(attention, profiles, centers, sigma=0.05)

    assert result.spread == pytest.approx(0.5, abs=1e-6)
    assert sum(result.coefficients.values()) == pytest.approx(1.0, abs=1e-6)
    assert result.coefficients["acoustic"] > 0.99
    torch.testing.assert_close(result.weights.sum(), torch.tensor(1.0))


def test_weighted_token_importance_normalizes_attention_and_weights():
    attention = torch.tensor([[2.0, 0.0], [0.0, 4.0]])
    head_weights = torch.tensor([1.0, 3.0])

    importance = weighted_token_importance(attention, head_weights)

    torch.testing.assert_close(importance, torch.tensor([0.25, 0.75]))


def test_select_tokens_returns_temporally_ordered_top_k():
    importance = torch.tensor([0.1, 0.8, 0.3, 0.7])

    selected = select_tokens(importance, pruning_ratio=0.5)

    torch.testing.assert_close(selected, torch.tensor([1, 3]))


def test_gaussian_route_rejects_non_positive_sigma():
    attention = torch.ones(2, 4)
    profiles = {"uniform": torch.ones(2)}
    centers = {"uniform": 0.0}

    with pytest.raises(ValueError, match="sigma"):
        gaussian_route(attention, profiles, centers, sigma=0.0)
