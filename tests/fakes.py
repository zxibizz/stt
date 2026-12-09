import numpy as np

from stt.engine import SAMPLE_RATE, Segment


class FakeStream:
    """Emits one word per loud packet, nothing for silence."""

    def feed(self, pcm):
        return " слово" if np.abs(pcm).max() > 0.1 else ""

    def flush(self):
        return ""


class FakeEngine:
    model_id = "fake"

    def __init__(self):
        self.decoded = []

    def new_stream(self):
        return FakeStream()

    def decode(self, audio):
        self.decoded.append(audio.size)
        return "Слово, слово."

    def speech_probs(self, audio):
        step = int(0.04 * SAMPLE_RATE)
        frames = audio[: audio.size // step * step].reshape(-1, step)
        return (np.abs(frames).max(axis=1) > 0.1).astype(np.float32)

    def decode_file(self, path):
        return 1.5, [Segment(0.0, 1.5, "Привет, мир.")]


def tone(seconds, amp=0.5):
    return (amp * np.ones(int(seconds * SAMPLE_RATE))).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
