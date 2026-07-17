from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from headrouter.config import configure_headrouter, load_profiles, load_routing_config


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPOSITORY_ROOT / "configs" / "qwen2_5_omni_3b" / "layer1"
ROUTING_CONFIG = REPOSITORY_ROOT / "configs" / "qwen2_5_omni_3b" / "routing.json"


def test_load_profiles_returns_normalized_sixteen_head_profiles():
    profiles = load_profiles(PROFILE_DIR)

    assert set(profiles) == {"semantic", "uniform", "acoustic"}
    for weights in profiles.values():
        assert weights.shape == (16,)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))


def test_load_routing_config_returns_matching_centers_and_sigma():
    centers, sigma = load_routing_config(ROUTING_CONFIG)

    assert set(centers) == {"semantic", "uniform", "acoustic"}
    assert centers["semantic"] < centers["uniform"] < centers["acoustic"]
    assert sigma == pytest.approx(0.006)


def test_configure_headrouter_sets_public_and_compatibility_options():
    config = SimpleNamespace()
    model = SimpleNamespace(thinker=SimpleNamespace(model=SimpleNamespace(config=config)))

    configure_headrouter(
        model,
        pruning_ratio=0.6,
        pruning_layer=2,
        profile_dir=PROFILE_DIR,
        routing_config=ROUTING_CONFIG,
    )

    assert config.headrouter is True
    assert config.headrouter_dynamic_routing is True
    assert config.headrouter_profile_dir == str(PROFILE_DIR.resolve())
    assert config.headrouter_profile_centers["uniform"] == pytest.approx(0.036)
    assert config.headrouter_routing_sigma == pytest.approx(0.006)
    assert config.audio_layer_idx == 2
    assert config.audio_prune_ratio == pytest.approx(0.6)
    assert config.hawk is True
    assert config.hawk_paper_mode is True
    assert config.hawk_paper_use_rope is False
    assert config.sss_alpha == pytest.approx(0.0)


def test_configure_headrouter_rejects_invalid_pruning_ratio():
    model = SimpleNamespace(config=SimpleNamespace())

    with pytest.raises(ValueError, match="pruning_ratio"):
        configure_headrouter(model, pruning_ratio=1.0)
