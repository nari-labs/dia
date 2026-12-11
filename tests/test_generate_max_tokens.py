import pytest
import torch

from dia.config import DecoderConfig, DiaConfig, EncoderConfig
from dia.model import Dia


MAX_AUDIO_LEN = 40


@pytest.fixture(scope="module")
def tiny_dia() -> Dia:
    torch.manual_seed(0)
    config = DiaConfig(
        encoder_config=EncoderConfig(
            head_dim=8,
            hidden_size=16,
            intermediate_size=32,
            max_position_embeddings=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_key_value_heads=2,
        ),
        decoder_config=DecoderConfig(
            cross_head_dim=8,
            cross_hidden_size=16,
            cross_num_attention_heads=2,
            cross_num_key_value_heads=2,
            head_dim=8,
            hidden_size=16,
            intermediate_size=32,
            max_position_embeddings=MAX_AUDIO_LEN,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_key_value_heads=1,
        ),
    )
    dia = Dia(config, device=torch.device("cpu"), load_dac=False)
    with torch.no_grad():
        for param in dia.model.parameters():
            param.normal_(0, 0.02)
    return dia


def test_generate_with_max_tokens_none_uses_config_length(tiny_dia):
    output = tiny_dia.generate("[S1] Hello.", max_tokens=None)

    assert output is not None
    assert output.shape[1] == tiny_dia.config.decoder_config.num_channels
    assert output.shape[0] <= MAX_AUDIO_LEN


def test_generate_rejects_max_tokens_beyond_model_length(tiny_dia):
    with pytest.raises(ValueError, match="max_tokens"):
        tiny_dia.generate("[S1] Hello.", max_tokens=MAX_AUDIO_LEN + 1)
