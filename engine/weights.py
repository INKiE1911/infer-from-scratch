from collections.abc import Container

from safetensors import safe_open
import torch

# safetensors reports dtypes as strings
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def list_tensors(path) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """{name: (shape, dtype)} from the file header only. No tensor data is read."""
    out = {}
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            s = f.get_slice(name)  # lazy handle: shape and dtype come from the header
            out[name] = (tuple(s.get_shape()), _DTYPES[s.get_dtype()])
    return out


def load_state(path, device, dtype, skip: Container[str] = ()) -> dict[str, torch.Tensor]:
    """{name: tensor} loaded straight onto `device` and cast to `dtype`. Names in `skip` are never read."""
    with safe_open(path, framework="pt", device=str(device)) as f:
        return {k: f.get_tensor(k).to(dtype) for k in f.keys() if k not in skip}
