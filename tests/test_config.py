import pytest

from engine.config import ModelConfig
from tests.conftest import REAL_PATH


@pytest.mark.slow
def test_real_config():
    c = ModelConfig.from_json(f"{REAL_PATH}/config.json")
    assert (c.hidden_size, c.num_layers, c.num_heads, c.num_kv_heads, c.head_dim) == (1024, 28, 16, 8, 128)
    assert (c.q_size, c.kv_size, c.n_rep) == (2048, 1024, 2)
    assert c.rope_theta == 1e6 and c.tie_word_embeddings


def test_tiny_config_with_rope_parameters(tiny_dir):
    c = ModelConfig.from_json(tiny_dir / "config.json")
    assert (c.hidden_size, c.num_layers, c.num_heads, c.num_kv_heads, c.head_dim) == (64, 2, 4, 2, 32)
    assert c.rope_theta == 1e6 and c.n_rep == 2
