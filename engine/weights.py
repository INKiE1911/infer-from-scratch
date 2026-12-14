import torch

def list_tensors(path) -> dict[str, tuple[tuple[int, ], torch.dtype]]:
    return {k: (tuple(v["shape"]), getattr(torch, v["dtype"])) for k, v in torch.load(path, map_location="cuda").items()}

def load_state(path, device, dtype) -> dict[str, torch.Tensor]:
    return {k: v.to(device=device, dtype=dtype) for k, v in torch.load(path, map_location="cuda").items()}

    
    