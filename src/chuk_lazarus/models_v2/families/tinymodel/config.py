"""Configuration for the TinyStories TinyModel v11 architecture."""

from __future__ import annotations

from typing import Any

from ..llama.config import LlamaConfig


class TinyModelConfig(LlamaConfig):
    """Llama-shaped TinyModel with Gemma-style embedding scaling."""

    model_type: str = "tinymodel"

    # v11's torch.view_as_complex implementation rotates adjacent pairs.
    rope_traditional: bool = True

    @property
    def embedding_scale(self) -> float:
        """TinyModel v11 multiplies token embeddings by sqrt(hidden_size)."""
        return self.hidden_size**0.5

    @classmethod
    def from_hf_config(
        cls,
        hf_config: dict[str, Any],
        weights: dict[str, Any] | None = None,
    ) -> TinyModelConfig:
        llama = LlamaConfig.from_hf_config(hf_config, weights)
        values = llama.model_dump()
        values["model_type"] = "tinymodel"
        values["rope_traditional"] = hf_config.get("rope_traditional", True)
        return cls(**values)

    @classmethod
    def tiny(cls) -> TinyModelConfig:
        return cls(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            max_position_embeddings=256,
            tie_word_embeddings=True,
        )
