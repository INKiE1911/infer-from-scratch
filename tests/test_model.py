import pytest
import torch

from tests.conftest import DEVICE


@torch.inference_mode()
def test_tiny_logits_match_hf(tiny, tiny_hf):
    ids = torch.randint(0, 1000, (13,), device=DEVICE)
    ours = tiny(ids, torch.arange(13, device=DEVICE))
    torch.testing.assert_close(ours, tiny_hf(ids[None]).logits[0], atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_tiny_layer_by_layer(tiny, tiny_hf):
    """Compare each decoder layer's output. If something breaks, the first layer that differs shows where."""
    hf_outs = []
    hooks = [layer.register_forward_hook(lambda m, args, out: hf_outs.append(out)) for layer in tiny_hf.model.layers]
    ids = torch.randint(0, 1000, (13,), device=DEVICE)
    tiny_hf(ids[None])
    for h in hooks:
        h.remove()
    pos = torch.arange(13, device=DEVICE)
    x, cos, sin = tiny.embed_tokens(ids), tiny.cos[pos], tiny.sin[pos]
    for i, layer in enumerate(tiny.layers):
        x = layer(x, cos, sin)
        torch.testing.assert_close(x, hf_outs[i][0], atol=1e-5, rtol=1e-5, msg=f"layer {i} differs")


@pytest.mark.slow
@torch.inference_mode()
def test_real_logits_match_hf(real, hf, tok):
    ids = torch.tensor(tok("The capital of France is").input_ids, device=DEVICE)
    ours = real(ids, torch.arange(len(ids), device=DEVICE))
    theirs = hf(ids[None]).logits[0]
    torch.testing.assert_close(ours, theirs, atol=1e-3, rtol=1e-3)
    assert ours[-1].argmax() == theirs[-1].argmax()
    assert "Paris" in tok.decode(ours[-1].argmax())
