import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.bias import causal_lower_right

from engine.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # Statistics in fp32, cast back, then scale: the same order as HF, so bf16 matches too.
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)


def rope_cos_sin(head_dim: int, theta: float, max_positions: int, device) -> tuple[Tensor, Tensor]:
    """cos, sin tables, each [max_positions, head_dim], fp32."""
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.outer(torch.arange(max_positions, device=device, dtype=torch.float32), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)  # dim j pairs with j + head_dim/2
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [T, heads, head_dim]; cos, sin [T, head_dim] already picked by position."""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal attention with GQA. q [Hq, Tq, d]; k, v [Hkv, Tk, d] -> [Hq, Tq, d].

    The Tq queries are the last Tq of the Tk positions, so query i may see key j only if j <= i.
    enable_gqa: query head h uses KV head h // n_rep (the repeat_interleave order).
    """
    Tq, Tk = q.shape[1], k.shape[1]
    q, k, v = q[None], k[None], v[None]  # SDPA's fused kernels need 4-D [batch, heads, T, d]
    if Tq == Tk:  # prefill: the usual causal mask
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    elif Tq == 1:  # decode: every key is in the past, so nothing is masked
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    else:  # new tokens after cached ones: is_causal=True would line up query 0 with key 0 (wrong),
        # so line up the last query with the last key instead
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(Tq, Tk), enable_gqa=True)
    return out[0]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.q_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.kv_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.kv_size, bias=False)
        self.o_proj = nn.Linear(cfg.q_size, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """x [T, d] -> [T, d]"""
        T = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(T, -1, self.head_dim))  # QK-norm comes before RoPE
        k = self.k_norm(self.k_proj(x).view(T, -1, self.head_dim))
        v = self.v_proj(x).view(T, -1, self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = attend(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))  # heads first
        return self.o_proj(out.transpose(0, 1).reshape(T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
