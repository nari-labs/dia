from dia.config import DecoderConfig, DiaConfig, EncoderConfig


def test_save_to_bare_filename_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = DiaConfig(encoder_config=EncoderConfig(), decoder_config=DecoderConfig())

    config.save("config.json")

    assert (tmp_path / "config.json").is_file()
    assert DiaConfig.load("config.json") == config
