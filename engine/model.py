from dataclasses import dataclass
import torch
import torch.nn as nn
from torch import Tensor
from engine.config import ModelConfig
from engine.layers import Attention, MLP, rope_cos_sin, apply_rope


class DecodeLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.Attention = Attention(config)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> torch.Tensor:
        attn_output = self.Attention(x, cos, sin)
        mlp_output = self.mlp(attn_output)
        return mlp_output
    
class Qwen3Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecodeLayer(config) for _ in range(config.num_layers)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_layer = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: Tensor, positions: Tensor) -> Tensor:
        x = self.embedding(input_ids)
        cos, sin = rope_cos_sin(self.config.head_dim, self.config.rope_theta, int(self.config.max_position_embeddings), input_ids.device)
        
        for layer in self.layers:
            x = layer(x, cos, sin)
        
        x = self.norm(x)
        logits = self.output_layer(x)
        return logits
    
    @classmethod
    def from_pretrained(cls, path, device="cuda", dtype=torch.float32) -> "Qwen3Model": 
        config = ModelConfig.from_json(f"{path}/config.json")
        model = cls(config).to(device=device, dtype=dtype)
        state_dict = torch.load(f"{path}/pytorch_model.bin", map_location=device)
        model.load_state_dict(state_dict)
        return model
    