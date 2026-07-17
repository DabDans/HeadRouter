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
    for private_path in ("/mnt/", "/data/", "/home/", "/Users/"):
        assert private_path not in source


def test_qwen_model_snapshot_invokes_gaussian_headrouter_routing():
    source = MODEL_PATH.read_text(encoding="utf-8")

    assert "headrouter_dynamic_routing" in source
    assert "gaussian_route(" in source
    assert "weighted_token_importance(" in source


def test_dit_attention_resolves_the_configured_attention_interface():
    source = MODEL_PATH.read_text(encoding="utf-8")

    assert "attention_interface = ALL_ATTENTION_FUNCTIONS[self._attn_implementation]" in source


def test_talker_forward_does_not_reference_thinker_pruning_state():
    tree = ast.parse(MODEL_PATH.read_text(encoding="utf-8"))
    talker_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Qwen2_5OmniTalkerModel"
    )
    forward = next(
        node
        for node in talker_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    loaded_names = {
        node.id
        for node in ast.walk(forward)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }

    assert not loaded_names.intersection({"K", "M", "seq_length", "random", "frame"})


def test_pruning_branches_use_the_causal_mask_name():
    source = MODEL_PATH.read_text(encoding="utf-8")

    assert "casual_mask" not in source
