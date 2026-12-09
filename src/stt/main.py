import logging
import os

import uvicorn

from .app import create_app


def engine_factory():
    from .engine import GigaAMEngine

    return GigaAMEngine(
        model_name=os.environ.get("STT_MODEL", "v4_rnnt"),
        future_context_ms=int(os.environ.get("STT_FUTURE_CONTEXT_MS", "320")),
        torch_threads=int(os.environ.get("STT_TORCH_THREADS", "1")),
        stream_int8=os.environ.get("STT_STREAM_INT8", "1") != "0",
        download_root=os.environ.get("STT_MODEL_DIR") or None,
    )


def main():
    logging.basicConfig(
        level=os.environ.get("STT_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        create_app(engine_factory),
        host=os.environ.get("STT_HOST", "0.0.0.0"),
        port=int(os.environ.get("STT_PORT", "8000")),
        ws_max_size=1 << 20,
        log_level="info",
    )


if __name__ == "__main__":
    main()
