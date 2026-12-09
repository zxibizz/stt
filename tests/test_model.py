"""Real GigaAM model: `make test-model` (downloads ~0.5 GB and test audio on first run)."""

import os
import urllib.request

import numpy as np
import pytest

pytestmark = pytest.mark.model
AUDIO = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav"
LONG_AUDIO = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/long_example.wav"


@pytest.fixture(scope="module")
def engine():
    from stt.engine import GigaAMEngine

    return GigaAMEngine()


@pytest.fixture(scope="module")
def audio(tmp_path_factory):
    import soundfile as sf

    path = os.path.join(tmp_path_factory.mktemp("a"), "example.wav")
    urllib.request.urlretrieve(AUDIO, path)
    data, sr = sf.read(path, dtype="float32")
    assert sr == 16000
    return path, data


def test_full_context(engine, audio):
    text = engine.decode(audio[1])
    assert text.startswith("Ничьих не требуя похвал")


def test_full_context_unchanged_by_streams(engine, audio):
    before = engine.decode(audio[1])
    engine.new_stream().feed(audio[1][:16000])
    assert engine.decode(audio[1]) == before


def test_dictation(engine, audio):
    from stt.session import DictationSession

    s = DictationSession(engine)
    events = []
    data = np.concatenate([audio[1], np.zeros(16000, dtype=np.float32)])
    for i in range(0, data.size, 3200):
        events += s.feed(data[i : i + 3200])
    events += s.finish()
    assert any(e.type == "partial" for e in events)
    finals = " ".join(e.text for e in events if e.type == "final")
    assert "лукоморья" in finals.lower()


def test_decode_file(engine, audio):
    duration, segments = engine.decode_file(audio[0])
    assert 10 < duration < 13 and "похвал" in segments[0].text


def test_decode_long_file_without_network(engine, tmp_path, monkeypatch):
    """>30 s goes through VAD segmentation; nothing may be loaded or downloaded on the way."""
    import gigaam
    import gigaam.vad_utils

    path = str(tmp_path / "long.wav")
    urllib.request.urlretrieve(LONG_AUDIO, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("model loading at request time")

    monkeypatch.setattr(gigaam.vad_utils, "get_vad_model", forbidden)
    monkeypatch.setattr(gigaam, "load_model", forbidden)
    duration, segments = engine.decode_file(path)
    assert duration > 60 and len(segments) >= 2
    assert "Вечерня отошла давно" in segments[0].text
