"""MLX implementation of the TinyStories TinyModel v11."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...backbones.base import BackboneOutput
from ...core.registry import register_model
from ...heads import LMHead
from ...models.base import Model, ModelOutput
from ..llama.model import LlamaModel
from .config import TinyModelConfig


class TinyModelModel(LlamaModel):
    """Llama backbone with TinyModel's required embedding scale."""

    def __init__(self, config: TinyModelConfig):
        super().__init__(config)
        self.config = config

    @property
    def embedding_scale(self) -> float:
        return self.config.embedding_scale

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        cache: list[Any] | None = None,
        output_hidden_states: bool = False,
    ) -> BackboneOutput:
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids) * self.embedding_scale

        if attention_mask is None:
            mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
            mask = mask.astype(hidden_states.dtype)
        else:
            mask = attention_mask

        all_hidden_states = (hidden_states,) if output_hidden_states else None
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache else None
            output = layer(hidden_states, mask=mask, cache=layer_cache)
            hidden_states = output.hidden_states
            new_cache.append(output.cache)
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

        hidden_states = self.norm(hidden_states)
        return BackboneOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            cache=new_cache,
        )


@register_model(
    model_type="tinymodel",
    architectures=["TinyModelForCausalLM"],
)
class TinyModelForCausalLM(Model):
    """TinyModel v11 causal language model."""

    def __init__(self, config: TinyModelConfig):
        super().__init__()
        self._config = config
        self.model = TinyModelModel(config)
        if config.tie_word_embeddings:
            self.lm_head = LMHead(
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
                tied_embeddings=self.model.embed_tokens,
            )
        else:
            self.lm_head = LMHead(
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
            )

    @property
    def config(self) -> TinyModelConfig:
        return self._config

    @property
    def backbone(self) -> nn.Module:
        return self.model

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        labels: mx.array | None = None,
        cache: list[Any] | None = None,
        output_hidden_states: bool = False,
    ) -> ModelOutput:
        backbone_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            output_hidden_states=output_hidden_states,
        )
        head_output = self.lm_head(
            hidden_states=backbone_output.last_hidden_state,
            labels=labels,
        )
        return ModelOutput(
            loss=head_output.loss,
            logits=head_output.logits,
            hidden_states=backbone_output.hidden_states,
            cache=backbone_output.cache,
        )
