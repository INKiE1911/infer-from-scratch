import os

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from engine.model import Qwen3Model

REAL_PATH = os.path.expanduser("~/models/Qwen3-0.6B")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def pytest_collection_modifyitems(config, items):
    if not os.path.isdir(REAL_PATH):
        skip = pytest.mark.skip(reason=f"real model not found at {REAL_PATH}")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    """A tiny random Qwen3 saved in the same file format as the real model."""
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=1000, hidden_size=64, intermediate_size=192,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():  # HF starts every norm weight at 1.0, which hides norm-weight bugs
        for name, w in model.named_parameters():
            if "norm" in name:
                w.uniform_(0.5, 1.5)
    path = tmp_path_factory.mktemp("tiny_qwen3")
    model.save_pretrained(path)  # writes config.json + model.safetensors
    return path


@pytest.fixture(scope="session")
def tiny_hf(tiny_dir):
    return AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).to(DEVICE).eval()


@pytest.fixture(scope="session")
def tiny(tiny_dir):
    return Qwen3Model.from_pretrained(tiny_dir, device=DEVICE)


@pytest.fixture(scope="session")
def hf():
    return AutoModelForCausalLM.from_pretrained(REAL_PATH, dtype=torch.float32).to(DEVICE).eval()


@pytest.fixture(scope="session")
def real():
    return Qwen3Model.from_pretrained(REAL_PATH, device=DEVICE)


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained(REAL_PATH)
