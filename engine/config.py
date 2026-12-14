from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    vocab_size : int
    hidden_size : int
    intermediate_size : int
    num_layers : int
    num_heads : int
    num_kv_heads : int
    head_dim : int
    rope_theta : float
    rms_norm_eps : float
    tie_word_embeddings : float
    max_position_embeddings : float
    bos_token_id : int | None
    eos_token_id : int | None
    
    @property
    def q_size(self) -> int:
        return self.num_heads * self.head_dim
    
    
    @property
    def kv_size(self) -> int:
        return self.num_kv_heads * self.head_dim
    
    
    @property
    def n_rep(self) -> int:
        return self.num_heads // self.num_kv_heads
        
    @classmethod
    def from_json(cls, path) -> "ModelConfig" :
        with open(path, "r") as f:
            import json
            data = json.load(f)
        return cls(**data)
        
        