"""GigaAM wrapper: one model in memory, shared by full-context decoding and live streams."""

from __future__ import annotations

import copy
import logging
import warnings
from dataclasses import dataclass
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
# GigaAM's short-form limit; longer audio goes through VAD segmentation.
SHORTFORM_MAX_SAMPLES = 30 * SAMPLE_RATE
VAD_STEP_S = 0.04
HEAD = "e2e"  # cased text with digits and punctuation; "raw" is lowercase words


class Stream(Protocol):
    def feed(self, pcm: np.ndarray) -> str: ...
    def flush(self) -> str: ...


class Engine(Protocol):
    model_id: str

    def new_stream(self) -> Stream: ...
    def decode(self, audio: np.ndarray) -> str: ...
    def speech_probs(self, audio: np.ndarray) -> np.ndarray: ...
    def decode_file(self, path: str) -> tuple[float, list[Segment]]: ...


@dataclass
class Segment:
    start: float
    end: float
    text: str


class GigaAMStream:
    def __init__(self, inner):
        self._inner = inner

    def feed(self, pcm: np.ndarray) -> str:
        import torch

        result = self._inner.transcribe_partial(torch.from_numpy(pcm))
        return result[HEAD].text if isinstance(result, dict) else result.text

    def flush(self) -> str:
        result = self._inner.flush()
        return result[HEAD].text if isinstance(result, dict) else result.text


class GigaAMEngine:
    def __init__(
        self,
        model_name: str = "v4_rnnt",
        future_context_ms: int = 320,
        torch_threads: int = 1,
        download_root: str | None = None,
        stream_int8: bool = True,
    ):
        import gigaam
        import torch

        torch.set_num_threads(torch_threads)
        self.model_id = f"gigaam-{model_name.split('_')[0]}"
        self.model_name = model_name
        self.future_context_ms = future_context_ms
        log.info("loading %s", model_name)
        self.model = gigaam.load_model(model_name, device="cpu", download_root=download_root)
        self.vad = gigaam.load_model("vad", device="cpu", download_root=download_root)
        # Streams get their own copy: GigaAMStreaming reconfigures the encoder it runs on.
        # Live partials run continuously, so by default the copy is int8 (~3x less CPU,
        # slightly weaker punctuation); finals are re-decoded by the fp32 model.
        self.stream_model = copy.deepcopy(self.model)
        if stream_int8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.stream_model.encoder = torch.ao.quantization.quantize_dynamic(
                    self.stream_model.encoder, {torch.nn.Linear}, dtype=torch.qint8
                )

    def new_stream(self) -> GigaAMStream:
        from gigaam.streaming import GigaAMStreaming

        inner = GigaAMStreaming(self.stream_model, self.future_context_ms)
        # Decode only the head we publish: the second head would double decoder work.
        inner._decoders = {HEAD: inner._decoders[HEAD]}
        inner.reset_state()
        return GigaAMStream(inner)

    def decode(self, audio: np.ndarray) -> str:
        """Full-context decoding of up to 30 s of 16 kHz mono float32 audio."""
        import torch

        if audio.size == 0:
            return ""
        audio = audio[:SHORTFORM_MAX_SAMPLES]
        m = self.model
        with torch.inference_mode():
            wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None]
            lengths = torch.full([1], wav.shape[-1])
            encoded, encoded_lengths = m.forward(wav, lengths)
            items = m._decode_head(
                m.heads[HEAD], m.decodings[HEAD], encoded, encoded_lengths, lengths, False
            )
        return items[0][0].strip()

    def speech_probs(self, audio: np.ndarray) -> np.ndarray:
        """Speech probability per VAD_STEP_S of audio."""
        import torch

        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        return self.vad.speech_probs(wav).numpy()

    def decode_file(self, path: str) -> tuple[float, list[Segment]]:
        """Any audio file ffmpeg can read, any length: long audio is split by GigaAM VAD."""
        import gigaam

        try:
            audio = gigaam.load_audio(path).numpy()
        except ValueError:  # ffmpeg decoded zero samples
            return 0.0, []
        duration = audio.size / SAMPLE_RATE
        if audio.size <= SHORTFORM_MAX_SAMPLES:
            text = self.decode(audio)
            return duration, [Segment(0.0, duration, text)] if text else []
        # Pass the loaded VAD: by default gigaam loads it again from its own cache dir and
        # downloads it if missing (the pod has no internet). Its step is VAD_STEP_S.
        assert abs(self.vad.step_sec - VAD_STEP_S) < 1e-9
        result = self.model.transcribe_longform(
            path, vad=lambda audio: self.vad.speech_probs(audio).numpy()
        )
        result = result[HEAD] if isinstance(result, dict) else result
        return duration, [
            Segment(float(s.start), float(s.end), s.text.strip())
            for s in result.segments
            if s.text.strip()
        ]
