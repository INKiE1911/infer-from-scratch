from dataclasses import dataclass
import json


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    bos_token_id: int | None
    eos_token_id: int | list[int] | None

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
    def from_json(cls, path) -> "ModelConfig":
        with open(path) as f:
            d = json.load(f)
        # The official file has a top-level rope_theta; files saved by transformers 5.x nest it.
        rope_theta = d["rope_theta"] if "rope_theta" in d else d["rope_parameters"]["rope_theta"]
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=d["num_attention_heads"],
            num_kv_heads=d["num_key_value_heads"],
            head_dim=d["head_dim"],
            rope_theta=float(rope_theta),
            rms_norm_eps=d["rms_norm_eps"],
            tie_word_embeddings=d["tie_word_embeddings"],
            max_position_embeddings=d["max_position_embeddings"],
            bos_token_id=d.get("bos_token_id"),
            eos_token_id=d.get("eos_token_id"),
        )
