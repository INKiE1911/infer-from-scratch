import pytest
import torch

from engine.config import ModelConfig
from engine.weights import list_tensors, load_state
from tests.conftest import DEVICE, REAL_PATH


def test_tiny_file_listing_and_skip(tiny_dir):
    cfg = ModelConfig.from_json(tiny_dir / "config.json")
    path = tiny_dir / "model.safetensors"
    tensors = list_tensors(path)
    assert len(tensors) == 11 * cfg.num_layers + 2  # transformers 5.x doesn't save the tied lm_head
    assert tensors["model.norm.weight"] == ((cfg.hidden_size,), torch.float32)
    state = load_state(path, DEVICE, torch.float32, skip={"model.norm.weight"})
    assert "model.norm.weight" not in state and len(state) == len(tensors) - 1


def _assert_params_equal(ours, hf):
    hf_params = {k.removeprefix("model."): v for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    ours_params = ours.state_dict()
    assert ours_params.keys() == hf_params.keys()
    for name, p in ours_params.items():
        assert torch.equal(p, hf_params[name]), name


def test_tiny_params_match_hf(tiny, tiny_hf):
    _assert_params_equal(tiny, tiny_hf)


@pytest.mark.slow
def test_real_file_and_puzzle():
    path = f"{REAL_PATH}/model.safetensors"
    tensors = list_tensors(path)
    assert len(tensors) == 11 * 28 + 2 + 1  # +1: lm_head.weight, the puzzle tensor
    assert tensors["model.norm.weight"] == ((1024,), torch.bfloat16)
    params = sum(torch.Size(s).numel() for name, (s, _) in tensors.items() if name != "lm_head.weight")
    assert params == 596_049_920
    state = load_state(path, DEVICE, torch.bfloat16)
    assert torch.equal(state["lm_head.weight"], state["model.embed_tokens.weight"])


@pytest.mark.slow
def test_real_params_match_hf(real, hf):
    _assert_params_equal(real, hf)
