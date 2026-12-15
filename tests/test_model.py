import pytest
import torch

from tests.conftest import DEVICE


@torch.inference_mode()
def test_tiny_logits_match_hf(tiny, tiny_hf):
    ids = torch.randint(0, 1000, (13,), device=DEVICE)
    ours = tiny(ids, torch.arange(13, device=DEVICE))
    torch.testing.assert_close(ours, tiny_hf(ids[None]).logits[0], atol=1e-4, rtol=1e-4)


@pytest.mark.slow
@torch.inference_mode()
def test_real_logits_match_hf(real, hf, tok):
    ids = torch.tensor(tok("The capital of France is").input_ids, device=DEVICE)
    ours = real(ids, torch.arange(len(ids), device=DEVICE))
    theirs = hf(ids[None]).logits[0]
    torch.testing.assert_close(ours, theirs, atol=1e-3, rtol=1e-3)
    assert ours[-1].argmax() == theirs[-1].argmax()
    assert "Paris" in tok.decode(ours[-1].argmax())
