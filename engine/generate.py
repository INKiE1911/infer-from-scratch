import torch


@torch.inference_mode()
def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> list[int]:
    """Returns the new ids only (including the stop token, like HF). No KV cache: each step reruns the whole prefix."""
    if not prompt_ids:
        raise ValueError("prompt_ids is empty: the model needs at least one token to start from")
    device = model.embed_tokens.weight.device
    ids = list(prompt_ids)
    new: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(torch.tensor(ids, device=device), torch.arange(len(ids), device=device))
        tok = int(logits[-1].argmax())
        new.append(tok)
        ids.append(tok)
        if tok in stop_ids:
            break
    return new
