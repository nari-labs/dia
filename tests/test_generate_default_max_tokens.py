import numpy as np
import torch

from dia.config import DecoderConfig, DiaConfig, EncoderConfig
from dia.model import Dia


class _FakeModel:
    def eval(self):
        return self


class _FakeState:
    def prepare_step(self, *args, **kwargs):
        pass


class _FakeOutput:
    prefill_steps = [1]
    generated_tokens = torch.zeros((1, 64, 9), dtype=torch.long)

    def get_tokens_at(self, step_from, step_to=None):
        return torch.zeros((1, 1, 9), dtype=torch.long)

    def update_one(self, *args, **kwargs):
        pass


def test_generate_uses_config_default_when_max_tokens_is_none(monkeypatch):
    config = DiaConfig(
        encoder_config=EncoderConfig(),
        decoder_config=DecoderConfig(max_position_embeddings=32),
    )
    dia = object.__new__(Dia)
    dia.config = config
    dia.device = torch.device("cpu")
    dia.model = _FakeModel()
    dia.load_dac = False

    captured = {}

    def fake_prepare_generation(text, audio_prompts, max_tokens=None, attn_fn=None):
        captured["max_tokens"] = max_tokens
        return _FakeState(), _FakeOutput()

    monkeypatch.setattr(dia, "_prepare_generation", fake_prepare_generation)
    monkeypatch.setattr(
        dia,
        "_decoder_step",
        lambda *args, **kwargs: torch.zeros((1, config.decoder_config.num_channels), dtype=torch.long),
    )
    monkeypatch.setattr(dia, "_generate_output", lambda *args, **kwargs: [np.zeros(1, dtype=np.float32)])

    audio = dia.generate("hello", max_tokens=None)

    assert captured["max_tokens"] == config.decoder_config.max_position_embeddings
    assert audio.shape == (1,)
