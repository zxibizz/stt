# stt

Сервис распознавания русской (и английской) речи на [GigaAM-v4](https://github.com/salute-developers/GigaAM) (MIT), CPU, один процесс:

- **`POST /v1/audio/transcriptions`** — совместим с OpenAI (Whisper API): файл любого формата и длины (ffmpeg, длинное режется встроенным VAD GigaAM), `response_format` = `json` | `text` | `verbose_json` | `srt` | `vtt`. Подходит любому клиенту OpenAI с `base_url`, поле `model` игнорируется.
- **`WS /v1/stream`** — живая диктовка: текст по ходу речи.
- **`GET /dictate.js`** — браузерный клиент (микрофон → WS → текст в поле ввода), **`GET /`** — демо, **`/docs`** — OpenAPI.

## Как устроена диктовка

Звук идёт потоком в стриминговый режим GigaAM-v4 (окно 320 мс; int8-копия энкодера — в ~3 раза дешевле по CPU) — это `partial`, текст отстаёт от речи на ~0.5–1 с. Когда VAD слышит паузу (0.8 с; в фразе длиннее 10 с — 0.4 с, длиннее 20 с — 0.2 с), аудио фразы распознаётся заново полной моделью fp32 с полным контекстом — точнее и с пунктуацией (WER на русском 5.99 против 8.5 у стриминга) — и приходит `final`, который заменяет `partial` этой фразы.

Протокол `WS /v1/stream?sample_rate=16000[&token=…]`:

- клиент → сервер: бинарные кадры PCM16LE моно (`sample_rate` 8000–48000, лучше 16000, ~100 мс на кадр); текст `{"type":"stop"}` — дописать и закрыть;
- сервер → клиент: `{"type":"ready"}`, `{"type":"partial","segment":N,"text":…}`, `{"type":"final","segment":N,"text":…}`, `{"type":"done"}`, `{"type":"error","message":…}`. Текст целиком — `final`/`partial` всех сегментов по порядку через пробел.
- 30 с без звука — сервер сам дописывает и закрывает.

## Подключить в веб-приложение

```html
<script src="https://stt.priv.bubas.cc/dictate.js"></script>
<script>
  SttDictation.attach(document.querySelector("textarea"), { button: document.querySelector("#mic") });
</script>
```

Текст вставляется в место курсора и обновляется по ходу речи; работает и с управляемыми полями React (нативный setter + событие `input`). Состояние кнопки — `data-state` = `idle|starting|listening|finishing`. Низкоуровнево: `new SttDictation({onText(text, {final}) {…}})`, `start()`, `stop()` (вернёт итоговый текст), `cancel()`. Микрофон в браузере — только на HTTPS-странице.

## Настройки (env)

| Переменная | По умолчанию | |
|---|---|---|
| `STT_PORT` | `8000` | |
| `STT_API_KEYS` | пусто — без ключей | через запятую; ключ — `Authorization: Bearer` или `?token=` |
| `STT_WORKERS` | `4` | потоков вычислений (≈ ядер) |
| `STT_MAX_STREAMS` | `6` | одновременных диктовок |
| `STT_TORCH_THREADS` | `1` | потоков torch на операцию (1 — меньше всего CPU на поток) |
| `STT_STREAM_INT8` | `1` | `0` — стриминг на fp32 (точнее partial, ~3× CPU) |
| `STT_FUTURE_CONTEXT_MS` | `320` | окно стриминга: 160 / 320 / 640 |
| `STT_MODEL` | `v4_rnnt` | или `multilingual_v2_rnnt` (21 язык, 774M) |
| `STT_MODEL_DIR` | `~/.cache/gigaam` | в образе веса уже лежат в `/models` |

## Ресурсы (i7-13700T, замеры 2026-12-09)

- Память ~2.2 ГБ (fp32 + int8 копия + VAD).
- Файл: 11 с аудио — ~0.5–0.9 с; 71 с — ~10 с.
- Диктовка: ~0.4–0.6 ядра на поток, 3 одновременных потока держат реальное время.

## Разработка

```bash
uv sync
make check        # ruff + тесты на фейковом движке
make test-model   # тесты с настоящей моделью (~0.5 ГБ при первом запуске; нужен ffmpeg)
make run
```

Выпуск: версия в `pyproject.toml` и `src/stt/__init__.py`, тег `vX.Y.Z` → GitHub Actions собирает `ghcr.io/zxibizz/stt:X.Y.Z`.
