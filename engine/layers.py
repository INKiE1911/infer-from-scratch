import torch 
from torch import Tensor, nn

from engine import config
from engine.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim)) #returns a learnable parameter scale of shape (dim,) initialized to ones, which will be used to scale the normalized input in the forward pass.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.norm(dim=-1, keepdim=True)
        return (x / (norm_x + self.eps)) * self.scale #returns the normalized input x scaled by the learnable parameter scale, where the normalization is done using the RMS (Root Mean Square) of x along the last dimension, with a small epsilon added for numerical stability.
    
def rope_cos_sin(head_dim: int, theta: float, max_positions: int, device) -> tuple[Tensor,Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_positions, device=device).type_as(inv_freq)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return freqs.cos(), freqs.sin() #returns cos and sin of the frequencies for rotary positional embeddings each of shape (max_positions, head_dim // 2) 

def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2) #returns the input tensor x with rotary positional embeddings applied, where the cosine and sine values are used to rotate the even and odd dimensions of x respectively. The output tensor has the same shape as the input tensor x. 

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.q_proj = nn.Linear(config.hidden_size, self.head_dim * self.num_heads, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.head_dim * self.num_kv_heads, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.head_dim * self.num_kv_heads, bias=False)
        self.o_proj = nn.Linear(self.head_dim * self.num_heads, config.hidden_size, bias=False)
        self.cos, self.sin = rope_cos_sin(self.head_dim, self.config.rope_theta, self.config.max_positions, self.config.device)
    
    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.size()
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        q = apply_rope(q, cos[:seq_len], sin[:seq_len])
        k = apply_rope(k, cos[:seq_len], sin[:seq_len])

        attn_weights = torch.einsum("bshd,bshd->bhs", q, k) / (self.head_dim ** 0.5)
        attn_weights = torch.softmax(attn_weights, dim=-1)

        attn_output = torch.einsum("bhs,bshd->bshd", attn_weights, v)
        attn_output = attn_output.contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn_output)

class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.activation(self.fc1(x)))