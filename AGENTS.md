# stt — для агентов

- Python через `uv`; `make check` зелёный перед коммитом; изменили движок — ещё `make test-model`.
- Логика диктовки (`session.py`) тестируется фейковым движком (`tests/fakes.py`), протокол WS — `tests/test_app.py`. Поменяли протокол — обновить README и `static/dictate.js`.
- Веса в образ запекаются при сборке; GigaAM закреплён коммитом в `pyproject.toml` (`tool.uv.sources`).
- Демо-страницу проверять скриншотом 390×844; браузерный клиент — Chromium с фейковым микрофоном (`--use-file-for-fake-audio-capture`).
