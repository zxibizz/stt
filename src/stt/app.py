"""HTTP and WebSocket API.

- POST /v1/audio/transcriptions — OpenAI-compatible (file in, text out), any length.
- WS   /v1/stream — live dictation: binary PCM16LE mono in, JSON partial/final events out.
- GET  /dictate.js — browser client: mic -> WS -> text in an input; GET / — demo page.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from .engine import SAMPLE_RATE, Engine, Segment
from .session import DictationSession

log = logging.getLogger(__name__)


@dataclass
class Settings:
    api_keys: list[str] = field(default_factory=list)
    workers: int = 4
    file_workers: int = 2
    max_streams: int = 6
    max_upload_mb: int = 200
    # Close a live stream after this long without audio from the client.
    idle_timeout_s: float = 30.0

    @classmethod
    def from_env(cls) -> Settings:
        keys = [k.strip() for k in os.environ.get("STT_API_KEYS", "").split(",") if k.strip()]
        return cls(
            api_keys=keys,
            workers=int(os.environ.get("STT_WORKERS", "4")),
            file_workers=int(os.environ.get("STT_FILE_WORKERS", "2")),
            max_streams=int(os.environ.get("STT_MAX_STREAMS", "6")),
            max_upload_mb=int(os.environ.get("STT_MAX_UPLOAD_MB", "200")),
            idle_timeout_s=float(os.environ.get("STT_IDLE_TIMEOUT_S", "30")),
        )


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _timestamp(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _subtitles(segments: list[Segment], vtt: bool) -> str:
    sep = "." if vtt else ","
    blocks = [
        ("" if vtt else f"{i}\n")
        + f"{_timestamp(s.start, sep)} --> {_timestamp(s.end, sep)}\n{s.text}\n"
        for i, s in enumerate(segments, 1)
    ]
    return ("WEBVTT\n\n" if vtt else "") + "\n".join(blocks)


FINISH_TIMEOUT_S = 120.0


class _ClientGone(Exception):
    pass


def _is_stop(text: str) -> bool:
    try:
        msg = json.loads(text)
    except ValueError:
        return False
    return isinstance(msg, dict) and msg.get("type") == "stop"


def pcm16_to_float(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE or audio.size == 0:
        return audio
    import torch
    import torchaudio.functional as F

    return F.resample(torch.from_numpy(audio), rate, SAMPLE_RATE).numpy()


def create_app(engine_factory: Callable[[], Engine], settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {"streams": 0}
    executor = ThreadPoolExecutor(max_workers=settings.workers, thread_name_prefix="stt")
    # Files get their own small pool: long uploads must not stall live dictation.
    file_executor = ThreadPoolExecutor(max_workers=settings.file_workers, thread_name_prefix="file")

    async def run(fn, *args, pool=executor):
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["engine"] = await run(engine_factory)
        log.info("ready: %s", state["engine"].model_id)
        yield
        executor.shutdown(wait=False, cancel_futures=True)
        file_executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="stt", lifespan=lifespan, docs_url="/docs", redoc_url=None)
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    def authorized(header: str | None, token: str | None) -> bool:
        if not settings.api_keys:
            return True
        given = token or ""
        if header and header.lower().startswith("bearer "):
            given = header[7:].strip()
        return any(secrets.compare_digest(given.encode(), k.encode()) for k in settings.api_keys)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if (
            request.method != "OPTIONS"  # CORS preflight carries no credentials
            and request.url.path.startswith("/v1/")
            and not authorized(
                request.headers.get("authorization"), request.query_params.get("token")
            )
        ):
            return _error(401, "invalid API key", "authentication_error")
        return await call_next(request)

    @app.get("/healthz")
    async def healthz():
        engine = state.get("engine")
        if engine is None:
            return _error(503, "loading", "unavailable")
        return {"ok": True, "model": engine.model_id, "streams": state["streams"]}

    @app.get("/v1/models")
    async def models():
        mid = state["engine"].model_id
        return {"object": "list", "data": [{"id": mid, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        model: str | None = Form(None),  # noqa: ARG001 — one model; any name accepted
        language: str | None = Form(None),  # noqa: ARG001 — Russian and English, auto
        prompt: str | None = Form(None),  # noqa: ARG001
        response_format: str = Form("json"),
    ):
        if response_format not in ("json", "text", "verbose_json", "srt", "vtt"):
            return _error(400, f"unsupported response_format: {response_format}")
        suffix = Path(file.filename or "audio").suffix[:10] or ".bin"
        limit = settings.max_upload_mb * 1024 * 1024
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            size = 0
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    return _error(413, f"file larger than {settings.max_upload_mb} MB")
                tmp.write(chunk)
            tmp.flush()
            try:
                duration, segments = await run(
                    state["engine"].decode_file, tmp.name, pool=file_executor
                )
            except (RuntimeError, ValueError) as exc:
                return _error(400, f"cannot decode audio: {exc}")
        text = " ".join(s.text for s in segments)
        if response_format == "text":
            return PlainTextResponse(text)
        if response_format in ("srt", "vtt"):
            return PlainTextResponse(_subtitles(segments, response_format == "vtt"))
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": "russian",
                "duration": duration,
                "text": text,
                "segments": [
                    {"id": i, "start": s.start, "end": s.end, "text": s.text}
                    for i, s in enumerate(segments)
                ],
            }
        return {"text": text}

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket, sample_rate: int = SAMPLE_RATE, token: str | None = None):
        if not authorized(ws.headers.get("authorization"), token):
            await ws.close(code=4401, reason="invalid API key")
            return
        if not 8000 <= sample_rate <= 48000:
            await ws.close(code=4400, reason="sample_rate must be 8000..48000")
            return
        await ws.accept()
        if state["streams"] >= settings.max_streams:
            with contextlib.suppress(Exception):
                await ws.send_json(
                    {"type": "error", "message": "too many live streams, retry later"}
                )
                await ws.close(code=1013)
            return
        state["streams"] += 1
        try:
            await serve_stream(ws, sample_rate)
        except (WebSocketDisconnect, _ClientGone):
            pass
        except Exception:
            log.exception("stream failed")
            with contextlib.suppress(Exception):
                await ws.send_json({"type": "error", "message": "internal error"})
                await ws.close(code=1011)
        finally:
            state["streams"] -= 1

    async def serve_stream(ws: WebSocket, sample_rate: int):
        engine = state["engine"]
        session = DictationSession(engine)
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()  # None = stop
        pending = bytearray()
        min_bytes = sample_rate // 10 * 2  # feed at least 100 ms at a time...
        max_bytes = min_bytes * 4  # ...and at most 400 ms, so pauses are seen even when behind

        def feed(data: bytes):
            return session.feed(resample(pcm16_to_float(data), sample_rate))

        async def send(obj: dict):
            try:
                await ws.send_json(obj)
            except Exception as exc:  # client went away mid-answer: not a server error
                raise _ClientGone from exc

        async def process():
            stopping = False
            while True:
                items = [await queue.get()]
                while not queue.empty():
                    items.append(queue.get_nowait())
                for item in items:
                    if item is None:
                        stopping = True
                    else:
                        pending.extend(item)
                while len(pending) >= min_bytes or (stopping and len(pending) >= 2):
                    n = min(len(pending), max_bytes)
                    n -= n % 2  # an odd trailing byte waits for its pair
                    data = bytes(pending[:n])
                    del pending[:n]
                    for ev in await run(feed, data):
                        await send(ev.as_dict())
                if stopping:
                    for ev in await run(session.finish):
                        await send(ev.as_dict())
                    await send({"type": "done"})
                    return

        await ws.send_json({"type": "ready", "model": engine.model_id, "sample_rate": sample_rate})
        worker = asyncio.create_task(process())
        receiver: asyncio.Future | None = None
        try:
            while True:
                receiver = asyncio.ensure_future(ws.receive())
                done, _ = await asyncio.wait(
                    {receiver, worker},
                    timeout=settings.idle_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if worker in done:
                    worker.result()  # re-raises a crash of the worker
                    break
                if not done:  # no audio for a while: finish what was said
                    queue.put_nowait(None)
                    await asyncio.wait_for(worker, FINISH_TIMEOUT_S)
                    break
                msg = receiver.result()
                receiver = None
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes"):
                    queue.put_nowait(msg["bytes"])
                elif msg.get("text") and _is_stop(msg["text"]):
                    queue.put_nowait(None)
                    await asyncio.wait_for(worker, FINISH_TIMEOUT_S)
                    break
            with contextlib.suppress(Exception):
                await ws.close()
        finally:
            worker.cancel()
            if receiver is not None:
                receiver.cancel()
            for task in (worker, receiver):  # retrieve exceptions nobody awaited
                if task is not None and task.done() and not task.cancelled():
                    task.exception()

    @app.get("/dictate.js")
    async def dictate_js():
        body = resources.files("stt").joinpath("static/dictate.js").read_text("utf-8")
        return Response(
            body, media_type="text/javascript", headers={"Cache-Control": "max-age=300"}
        )

    @app.get("/")
    async def index():
        body = resources.files("stt").joinpath("static/index.html").read_text("utf-8")
        return Response(body, media_type="text/html")

    return app
