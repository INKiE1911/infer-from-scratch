import torch
import torch.nn.functional as F
from torch import Tensor, nn

from engine.config import ModelConfig
from engine.layers import MLP, Attention, RMSNorm, rope_cos_sin
from engine.weights import load_state


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Model(nn.Module):
    # Module names match the checkpoint (minus the "model." prefix), so loading is a plain load_state_dict.
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        # shortcut: lm_head is always tied to embed_tokens; add an lm_head Linear for untied models (Qwen3-8B+).
        if not cfg.tie_word_embeddings:
            raise NotImplementedError("only a tied lm_head is supported (tie_word_embeddings must be true)")
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # Plain attributes, not buffers, so model.to(bf16) can't round the tables; build the model on its device.
        self.cos, self.sin = rope_cos_sin(
            cfg.head_dim, cfg.rope_theta, cfg.max_position_embeddings, self.embed_tokens.weight.device
        )

    def forward(self, input_ids: Tensor, positions: Tensor) -> Tensor:
        """input_ids, positions [T] -> logits [T, vocab]"""
        x = self.embed_tokens(input_ids)
        cos, sin = self.cos[positions], self.sin[positions]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return F.linear(self.norm(x), self.embed_tokens.weight)  # tied lm_head

    @classmethod
    def from_pretrained(cls, path, device="cuda", dtype=torch.float32) -> "Qwen3Model":
        cfg = ModelConfig.from_json(f"{path}/config.json")
        with torch.device(device):
            model = cls(cfg)
        model.to(dtype).requires_grad_(False).eval()
        # The 1.5 GB puzzle: the real file also stores lm_head.weight, an exact copy of
        # embed_tokens (0.31 GB in bf16). The lm_head is tied, so we never read the copy.
        state = load_state(f"{path}/model.safetensors", device, dtype, skip={"lm_head.weight"})
        # strict=True raises on missing/unexpected names and on any shape mismatch.
        model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        return model
