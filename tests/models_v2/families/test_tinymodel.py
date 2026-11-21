"""Tests for the TinyModel v11 family."""

import mlx.core as mx

from chuk_lazarus.models_v2.families.registry import (
    ModelFamilyType,
    detect_model_family,
)
from chuk_lazarus.models_v2.families.tinymodel import (
    TinyModelConfig,
    TinyModelForCausalLM,
)


def test_family_detection():
    assert (
        detect_model_family(
            {
                "model_type": "tinymodel",
                "architectures": ["TinyModelForCausalLM"],
            }
        )
        == ModelFamilyType.TINYMODEL
    )


def test_config_maps_hf_shape_and_exposes_scale():
    config = TinyModelConfig.from_hf_config(
        {
            "model_type": "tinymodel",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "bos_token_id": 2,
            "eos_token_id": 3,
            "pad_token_id": 0,
        }
    )
    assert config.embedding_scale == 8.0
    assert config.model_type == "tinymodel"
    assert config.rope_traditional is True


def test_forward_and_hidden_state_contract():
    config = TinyModelConfig.tiny()
    model = TinyModelForCausalLM(config)
    ids = mx.array([[2, 10, 11]])
    output = model(ids, output_hidden_states=True)
    mx.eval(output.logits)
    assert output.logits.shape == (1, 3, config.vocab_size)
    assert output.hidden_states is not None
    assert len(output.hidden_states) == config.num_hidden_layers + 1
    embedded = model.model.embed_tokens(ids) * config.embedding_scale
    mx.eval(embedded)
    assert mx.allclose(output.hidden_states[0], embedded)
