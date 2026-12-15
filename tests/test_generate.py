import pytest
import torch

from engine.generate import greedy_generate
from tests.conftest import DEVICE

STOP = {151643, 151645}  # <|endoftext|>, <|im_end|>; both are in generation_config.json


def _hf_greedy(hf, prompt_ids, n):
    ids = torch.tensor([prompt_ids], device=DEVICE)
    out = hf.generate(ids, do_sample=False, max_new_tokens=n, eos_token_id=list(STOP), pad_token_id=151643)
    return out[0, len(prompt_ids):].tolist()


def test_tiny_greedy_matches_hf(tiny, tiny_hf):
    prompt = [5, 17, 300, 42]
    ours = greedy_generate(tiny, prompt, 20, stop_ids=set())
    theirs = tiny_hf.generate(torch.tensor([prompt], device=DEVICE), do_sample=False, max_new_tokens=20, min_new_tokens=20)
    assert ours == theirs[0, len(prompt):].tolist()


def test_empty_prompt_raises(tiny):
    with pytest.raises(ValueError, match="empty"):
        greedy_generate(tiny, [], 5, stop_ids=set())


@pytest.mark.slow
@pytest.mark.parametrize("prompt", [
    "The capital of France is",
    "def fibonacci(n):",
    "Water boils at",
    "Once upon a time,",
    "The three laws of motion are",
])
def test_real_greedy_matches_hf(real, hf, tok, prompt):
    ids = tok(prompt).input_ids
    ours = greedy_generate(real, ids, 50, STOP)
    theirs = _hf_greedy(hf, ids, 50)
    assert ours == theirs, tok.decode(ours) + " | " + tok.decode(theirs)
