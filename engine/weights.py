from safetensors import safe_open
import torch

# safetensors reports dtypes as strings
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def list_tensors(path) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    with safe_open(path, framework="pt") as f:
        return {
            k: (tuple(f.get_slice(k).get_shape()), _DTYPES[f.get_slice(k).get_dtype()])
            for k in f.keys()
        }


def load_state(path, device, dtype) -> dict[str, torch.Tensor]:
    with safe_open(path, framework="pt", device=str(device)) as f:
        return {k: f.get_tensor(k).to(dtype) for k in f.keys()}
