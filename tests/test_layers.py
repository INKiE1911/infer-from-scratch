import pytest
import torch
import torch.nn.functional as F

from engine.layers import RMSNorm, apply_rope, attend, rope_cos_sin
from tests.conftest import DEVICE


def naive_attention(q, k, v):
    """Attention written out step by step (the reference). q [Hq, Tq, d]; k, v [Hkv, Tk, d].
    The queries are the last Tq of the Tk positions."""
    Hq, Tq, d = q.shape
    Hkv, Tk, _ = k.shape
    k = k.repeat_interleave(Hq // Hkv, dim=0)  # query head h uses KV head h // n_rep
    v = v.repeat_interleave(Hq // Hkv, dim=0)
    scores = q.float() @ k.float().transpose(1, 2) / d**0.5  # [Hq, Tq, Tk]
    q_pos = torch.arange(Tk - Tq, Tk, device=q.device)  # absolute positions of the queries
    k_pos = torch.arange(Tk, device=q.device)
    scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], float("-inf"))  # key j visible only if j <= i
    return (torch.softmax(scores, dim=-1) @ v.float()).to(q.dtype)


# (Tq, Tk): prefill of 1 and 11 tokens, decode (1 new token after 8 cached), a 4-token chunk after 5 cached
@pytest.mark.parametrize("Tq, Tk", [(1, 1), (11, 11), (1, 9), (4, 9)])
def test_attend_matches_hand_written(Tq, Tk):
    torch.manual_seed(0)
    q = torch.randn(4, Tq, 32, device=DEVICE)
    k, v = torch.randn(2, Tk, 32, device=DEVICE), torch.randn(2, Tk, 32, device=DEVICE)
    torch.testing.assert_close(attend(q, k, v), naive_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_rmsnorm_worked_example():
    y = RMSNorm(4, 1e-6)(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    torch.testing.assert_close(y, torch.tensor([0.3651, 0.7303, 1.0954, 1.4606]), atol=1e-4, rtol=0)


@torch.inference_mode()
def test_rmsnorm_matches_hf(tiny, tiny_hf):
    torch.manual_seed(0)
    for ours, theirs, shape in [
        (tiny.layers[0].input_layernorm, tiny_hf.model.layers[0].input_layernorm, (7, 64)),
        (tiny.layers[0].self_attn.q_norm, tiny_hf.model.layers[0].self_attn.q_norm, (7, 4, 32)),
    ]:
        x = torch.randn(shape, device=DEVICE)
        torch.testing.assert_close(ours(x), theirs(x), atol=1e-5, rtol=1e-5)


def test_rope_worked_example():
    # position 5, pair j=1 of head_dim 128: dims 1 and 65
    cos, sin = rope_cos_sin(128, 1e6, 6, "cpu")
    x = torch.zeros(1, 1, 128)
    x[..., 1] = 1.0
    y = apply_rope(x, cos[5:6], sin[5:6])
    torch.testing.assert_close(y[0, 0, [1, 65]], torch.tensor([-0.631, -0.776]), atol=1e-3, rtol=0)


@torch.inference_mode()
def test_rope_tables_match_hf(tiny, tiny_hf):
    pos = torch.arange(9, device=DEVICE)
    x = torch.zeros(1, 9, 64, device=DEVICE)
    cos, sin = tiny_hf.model.rotary_emb(x, pos[None])
    torch.testing.assert_close(tiny.cos[pos], cos[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(tiny.sin[pos], sin[0], atol=1e-6, rtol=0)


def test_rope_relative_distance_and_length():
    torch.manual_seed(0)
    cos, sin = rope_cos_sin(128, 1e6, 200, "cpu")
    q, k = torch.randn(1, 1, 128), torch.randn(1, 1, 128)
    rot = lambda x, m: apply_rope(x, cos[m : m + 1], sin[m : m + 1])
    torch.testing.assert_close((rot(q, 10) * rot(k, 7)).sum(), (rot(q, 103) * rot(k, 100)).sum(), atol=1e-4, rtol=0)
    torch.testing.assert_close(rot(q, 150).norm(), q.norm())


@torch.inference_mode()
def test_attention_matches_hf(tiny, tiny_hf):
    saved = {}

    def hook(module, args, kwargs, output):
        saved["x"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        saved["out"] = output[0]

    h = tiny_hf.model.layers[0].self_attn.register_forward_hook(hook, with_kwargs=True)
    for T in (1, 11):
        ids = torch.randint(0, 1000, (1, T), device=DEVICE)
        tiny_hf(ids)
        pos = torch.arange(T, device=DEVICE)
        ours = tiny.layers[0].self_attn(saved["x"][0], tiny.cos[pos], tiny.sin[pos])
        torch.testing.assert_close(ours, saved["out"][0], atol=1e-5, rtol=1e-5)
    h.remove()


@torch.inference_mode()
def test_mlp_matches_hf(tiny, tiny_hf):
    x = torch.randn(7, 64, device=DEVICE)
    torch.testing.assert_close(tiny.layers[0].mlp(x), tiny_hf.model.layers[0].mlp(x), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(F.silu(torch.tensor([1.0, -1.0])), torch.tensor([0.7311, -0.2689]), atol=1e-4, rtol=0)
