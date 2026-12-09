"""Live dictation: streaming partials, then a full-context final per phrase.

The streaming decoder shows text ~0.5-1 s behind speech. When the speaker pauses (GigaAM VAD
hears no speech for 0.8 s, less in long phrases), the phrase's audio is decoded again in full
context — more accurate text and punctuation — and published as `final`; the client replaces
the partial with it. Phrases longer than `max_final_s` keep the streaming text as final.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import SAMPLE_RATE, SHORTFORM_MAX_SAMPLES, VAD_STEP_S, Engine


@dataclass
class Event:
    type: str  # "partial" | "final"
    segment: int
    text: str

    def as_dict(self) -> dict:
        return {"type": self.type, "segment": self.segment, "text": self.text}


@dataclass
class DictationSession:
    engine: Engine
    # Pause that ends a phrase, shrinking as the phrase grows: (phrase longer than, pause).
    pauses: tuple[tuple[float, float], ...] = ((0.0, 0.8), (10.0, 0.4), (20.0, 0.2))
    max_final_s: float = SHORTFORM_MAX_SAMPLES / SAMPLE_RATE
    # Audio kept before the first partial (which lags speech by up to ~1 s), so the
    # full-context pass sees the onset of the first word.
    lead_in_s: float = 1.5
    vad_window_s: float = 2.0
    vad_threshold: float = 0.4
    segment: int = 0
    _stream: object = field(init=False, repr=False)
    _audio: list[np.ndarray] = field(init=False, default_factory=list, repr=False)
    _samples: int = field(init=False, default=0)
    _text: str = field(init=False, default="")

    def __post_init__(self):
        self._stream = self.engine.new_stream()

    def feed(self, pcm: np.ndarray) -> list[Event]:
        """pcm: 16 kHz mono float32 in [-1, 1]."""
        if pcm.size == 0:
            return []
        delta = self._stream.feed(pcm)
        self._audio.append(pcm)
        self._samples += pcm.size
        events: list[Event] = []
        if delta.strip() or (delta and self._text):
            self._text += delta
            events.append(Event("partial", self.segment, self._text.strip()))
        if not self._text.strip():
            self._trim_lead_in()
            return events
        length = self._samples / SAMPLE_RATE
        pause = [p for start, p in self.pauses if length > start][-1]
        if self._trailing_silence() >= pause:
            events.extend(self._finalize())
        return events

    def finish(self) -> list[Event]:
        return self._finalize()

    def _trailing_silence(self) -> float:
        """Seconds of non-speech at the end of the phrase audio, by VAD."""
        need = int(self.vad_window_s * SAMPLE_RATE)
        chunks, have = [], 0
        for chunk in reversed(self._audio):
            chunks.append(chunk)
            have += chunk.size
            if have >= need:
                break
        window = np.concatenate(chunks[::-1])[-need:]
        probs = self.engine.speech_probs(window)
        speech = np.flatnonzero(probs >= self.vad_threshold)
        steps = probs.size if speech.size == 0 else probs.size - 1 - speech[-1]
        return steps * VAD_STEP_S

    def _trim_lead_in(self):
        keep = int(self.lead_in_s * SAMPLE_RATE)
        if self._samples <= keep * 2:
            return
        audio = np.concatenate(self._audio)[-keep:]
        self._audio, self._samples = [audio], audio.size

    def _finalize(self) -> list[Event]:
        self._text += self._stream.flush()
        streamed = self._text.strip()
        events: list[Event] = []
        if streamed:
            text = streamed
            if self._samples <= self.max_final_s * SAMPLE_RATE:
                text = self.engine.decode(np.concatenate(self._audio)) or streamed
            events.append(Event("final", self.segment, text))
            self.segment += 1
        self._stream = self.engine.new_stream()
        self._audio, self._samples, self._text = [], 0, ""
        return events
