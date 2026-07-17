import ast
from pathlib import Path


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "headrouter"
    / "models"
    / "modeling_qwen2_5_omni.py"
)


def test_qwen_model_snapshot_is_valid_python_without_private_paths():
    source = MODEL_PATH.read_text(encoding="utf-8")

    ast.parse(source)
    assert "transformers.models.qwen2_5_omni.configuration_qwen2_5_omni" in source
    for private_path in ("/mnt/", "/data/", "/home/", "hepeize-20251016"):
        assert private_path not in source


def test_qwen_model_snapshot_invokes_gaussian_headrouter_routing():
    source = MODEL_PATH.read_text(encoding="utf-8")

    assert "headrouter_dynamic_routing" in source
    assert "gaussian_route(" in source
    assert "weighted_token_importance(" in source
