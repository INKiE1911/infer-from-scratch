import torch

@torch.inference_mode()
def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) ->list[int]:
    device = next(model.parameters()).device
    input_ids = torch.tensor(prompt_ids, device=device).unsqueeze(0)
    positions = torch.arange(len(prompt_ids), device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        logits = model(input_ids, positions)
        next_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
        input_ids = torch.cat([input_ids, torch.tensor([[next_token_id]], device=device)], dim=1)
        positions = torch.cat([positions, torch.tensor([[positions[0, -1] + 1]], device=device)], dim=1)

        if next_token_id in stop_ids:
            break

    return input_ids.squeeze(0).tolist()