"""Core routing equations used by HeadRouter.

The functions in this module are model-independent and operate on the
position-agnostic per-head text-to-audio attention distributions described in
the paper.
"""

from dataclasses import dataclass
import math
from typing import Dict, Mapping

import torch


@dataclass(frozen=True)
class RoutingResult:
    """Output of Gaussian soft routing for one input sample."""

    weights: torch.Tensor
    coefficients: Dict[str, float]
    selectivity: torch.Tensor
    spread: float


def _normalize_attention(per_head_attention: torch.Tensor) -> torch.Tensor:
    if per_head_attention.ndim != 2:
        raise ValueError("per_head_attention must have shape [heads, audio_tokens]")
    if per_head_attention.shape[0] == 0 or per_head_attention.shape[1] == 0:
        raise ValueError("per_head_attention cannot have an empty dimension")
    if not torch.isfinite(per_head_attention).all():
        raise ValueError("per_head_attention must contain only finite values")
    if (per_head_attention < 0).any():
        raise ValueError("per_head_attention must be non-negative")

    row_sums = per_head_attention.sum(dim=-1, keepdim=True)
    if (row_sums <= 0).any():
        raise ValueError("each attention head must have positive mass")
    return per_head_attention / row_sums


def compute_selectivity(per_head_attention: torch.Tensor) -> torch.Tensor:
    """Compute entropy-normalized selectivity for every attention head."""

    probabilities = _normalize_attention(per_head_attention.float())
    num_audio_tokens = probabilities.shape[-1]
    if num_audio_tokens == 1:
        return torch.ones(probabilities.shape[0], device=probabilities.device)

    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    return (1.0 - entropy / math.log(num_audio_tokens)).clamp(0.0, 1.0)


def _normalize_profiles(
    profiles: Mapping[str, torch.Tensor],
    centers: Mapping[str, float],
    num_heads: int,
) -> Dict[str, torch.Tensor]:
    if not profiles:
        raise ValueError("profiles cannot be empty")
    if set(profiles) != set(centers):
        raise ValueError("profiles and centers must use the same names")

    normalized: Dict[str, torch.Tensor] = {}
    for name, weights in profiles.items():
        tensor = torch.as_tensor(weights, dtype=torch.float32)
        if tensor.ndim != 1 or tensor.numel() != num_heads:
            raise ValueError(f"profile {name!r} must contain {num_heads} head weights")
        if not torch.isfinite(tensor).all() or (tensor < 0).any() or tensor.sum() <= 0:
            raise ValueError(f"profile {name!r} must contain finite non-negative weights")
        center = float(centers[name])
        if not math.isfinite(center):
            raise ValueError(f"center for profile {name!r} must be finite")
        normalized[name] = tensor / tensor.sum()
    return normalized


def gaussian_route(
    per_head_attention: torch.Tensor,
    profiles: Mapping[str, torch.Tensor],
    centers: Mapping[str, float],
    sigma: float,
) -> RoutingResult:
    """Softly mix fixed head-weight profiles using a Gaussian router."""

    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite value")

    selectivity = compute_selectivity(per_head_attention)
    spread_tensor = selectivity.std(unbiased=False)
    spread = float(spread_tensor.item())
    normalized_profiles = _normalize_profiles(profiles, centers, per_head_attention.shape[0])
    names = list(normalized_profiles)

    logits = torch.tensor(
        [-(spread - float(centers[name])) ** 2 / (2.0 * sigma**2) for name in names],
        dtype=torch.float32,
        device=per_head_attention.device,
    )
    alpha = torch.softmax(logits, dim=0)
    stacked_profiles = torch.stack(
        [normalized_profiles[name].to(per_head_attention.device) for name in names]
    )
    mixed_weights = (alpha[:, None] * stacked_profiles).sum(dim=0)
    mixed_weights = mixed_weights / mixed_weights.sum()

    return RoutingResult(
        weights=mixed_weights,
        coefficients={name: float(alpha[index].item()) for index, name in enumerate(names)},
        selectivity=selectivity,
        spread=spread,
    )


def weighted_token_importance(
    per_head_attention: torch.Tensor,
    head_weights: torch.Tensor,
) -> torch.Tensor:
    """Aggregate per-head attention into one importance score per audio token."""

    probabilities = _normalize_attention(per_head_attention.float())
    weights = torch.as_tensor(head_weights, dtype=torch.float32, device=probabilities.device)
    if weights.ndim != 1 or weights.numel() != probabilities.shape[0]:
        raise ValueError("head_weights must contain one value per attention head")
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("head_weights must contain finite non-negative values")
    weights = weights / weights.sum()
    return (probabilities * weights[:, None]).sum(dim=0)


def select_tokens(
    importance: torch.Tensor,
    pruning_ratio: float,
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Return top-k token indices in temporal order."""

    if importance.ndim != 1 or importance.numel() == 0:
        raise ValueError("importance must be a non-empty one-dimensional tensor")
    if not torch.isfinite(importance).all():
        raise ValueError("importance must contain only finite values")
    if not math.isfinite(pruning_ratio) or not 0.0 <= pruning_ratio < 1.0:
        raise ValueError("pruning_ratio must satisfy 0 <= pruning_ratio < 1")
    if min_tokens_to_keep < 1:
        raise ValueError("min_tokens_to_keep must be at least 1")

    keep_count = max(min_tokens_to_keep, int(importance.numel() * (1.0 - pruning_ratio)))
    keep_count = min(keep_count, importance.numel())
    return importance.topk(keep_count).indices.sort().values
