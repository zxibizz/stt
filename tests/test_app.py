import numpy as np
import pytest
from fakes import FakeEngine, silence, tone
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stt.app import Settings, create_app


def client(**kw):
    return TestClient(create_app(FakeEngine, Settings(**kw)))


def pcm16(audio):
    return (audio * 32767).astype("<i2").tobytes()


def test_health_and_models():
    with client() as c:
        assert c.get("/healthz").json()["model"] == "fake"
        assert c.get("/v1/models").json()["data"][0]["id"] == "fake"


@pytest.mark.parametrize(
    "fmt,check",
    [
        ("json", lambda r: r.json() == {"text": "Привет, мир."}),
        ("text", lambda r: r.text == "Привет, мир."),
        ("verbose_json", lambda r: r.json()["segments"][0]["end"] == 1.5),
        ("srt", lambda r: "00:00:00,000 --> 00:00:01,500" in r.text),
        ("vtt", lambda r: r.text.startswith("WEBVTT")),
    ],
)
def test_transcriptions(fmt, check):
    with client() as c:
        r = c.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", b"RIFF....", "audio/wav")},
            data={"model": "whisper-1", "response_format": fmt},
        )
        assert r.status_code == 200 and check(r)


def test_upload_limit():
    with client(max_upload_mb=1) as c:
        r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"0" * (2 << 20))})
        assert r.status_code == 413


def test_api_keys():
    with client(api_keys=["k1"]) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer k1"}).status_code == 200
        assert c.get("/v1/models?token=k1").status_code == 200
        assert c.get("/healthz").status_code == 200


def test_stream_partial_final_done():
    with client() as c, c.websocket_connect("/v1/stream") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(pcm16(tone(0.3)))
        ws.send_bytes(pcm16(silence(1.0)))
        ws.send_json({"type": "stop"})
        events = []
        while True:
            m = ws.receive_json()
            events.append(m)
            if m["type"] == "done":
                break
    types = [e["type"] for e in events]
    assert "partial" in types
    assert {"type": "final", "segment": 0, "text": "Слово, слово."} in events
    assert types[-1] == "done"


def test_stream_resamples():
    with client() as c, c.websocket_connect("/v1/stream?sample_rate=48000") as ws:
        assert ws.receive_json()["sample_rate"] == 48000
        ws.send_bytes(pcm16(np.full(48000 // 2, 0.5, dtype=np.float32)))
        ws.send_json({"type": "stop"})
        events = []
        while (m := ws.receive_json())["type"] != "done":
            events.append(m)
        assert events[-1]["type"] == "final"


def test_stream_auth_and_limits():
    with client(api_keys=["k1"]) as c:
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/v1/stream") as ws:
            ws.receive_json()
        with c.websocket_connect("/v1/stream?token=k1") as ws:
            assert ws.receive_json()["type"] == "ready"
    with client(max_streams=0) as c, c.websocket_connect("/v1/stream") as ws:
        assert ws.receive_json()["type"] == "error"


def test_static():
    with client() as c:
        assert "SttDictation" in c.get("/dictate.js").text
        assert "dictate.js" in c.get("/").text


def test_stream_odd_frames_and_worker_crash():
    # odd-sized frames keep alignment: 3 + 1 bytes = 2 samples
    with client() as c, c.websocket_connect("/v1/stream") as ws:
        ws.receive_json()
        data = pcm16(tone(0.3))
        ws.send_bytes(data[:3])
        ws.send_bytes(data[3:])
        ws.send_json({"type": "stop"})
        events = []
        while (m := ws.receive_json())["type"] != "done":
            events.append(m)
        assert events[-1]["text"] == "Слово, слово."


def test_stream_engine_error_reported():
    class Broken(FakeEngine):
        def decode(self, audio):
            raise RuntimeError("boom")

    app = create_app(Broken, Settings())
    with TestClient(app) as c, c.websocket_connect("/v1/stream") as ws:
        ws.receive_json()
        ws.send_bytes(pcm16(tone(0.3)))
        ws.send_json({"type": "stop"})
        types = []
        while True:
            m = ws.receive_json()
            types.append(m["type"])
            if m["type"] == "error":
                break
        assert c.get("/healthz").json()["streams"] == 0


def test_cors_preflight_with_keys():
    with client(api_keys=["k1"]) as c:
        r = c.options(
            "/v1/audio/transcriptions",
            headers={"Origin": "https://x.example", "Access-Control-Request-Method": "POST"},
        )
        assert r.status_code == 200
        assert c.get("/v1/models?token=%C3%A9").status_code == 401
