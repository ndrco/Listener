# Listener

[English version](README.md) · [Установка и обновление](INSTALL_RUS.md) · [Голосовые диалоги](docs/codex_RUS.md) · [Настройка пауз](docs/audio_RUS.md#проверка-пауз)

Listener позволяет разговаривать с Codex через микрофон и читать историю
в браузере. GigaAM Multilingual v2 распознаёт речь на компьютере, SpeechGate
выбирает обращения, а Piper озвучивает ответ. В обычном режиме можно задать
вопрос как со словом «Кодекс», так и без него.

**Что передаётся ассистенту.** В [конфигурации репозитория](config/config.json)
выбран `codex`. В Codex CLI уходит текст принятых фраз. Звук обрабатывается
локально. Для проверки без передачи текста выбери `local` до запуска микрофона.
OpenClaw для обоих вариантов не требуется.

## Быстрый старт

1. Выполни [установку](INSTALL_RUS.md). Для Linux нужен Python 3.12. Выбери
   профиль CPU, CUDA 12.8 или CUDA 12.8 с VoxCPM2. Подготовь GigaAM, Silero VAD,
   классификатор SpeechGate и голос Piper. Веса моделей в Git не входят.
2. Выбери `assistant.provider` в `config/config.json`. При переходе со старой
   версии проверь этот раздел явно. Без него сохраняется маршрут OpenClaw.

| Провайдер | Что происходит с принятыми фразами |
| --- | --- |
| `codex` | Codex CLI ведёт отдельный разговор. Для входа через ChatGPT выполни `codex login`, затем `codex login status`. |
| `local` | Работают распознавание, SpeechGate и локальный API. Запросы к ассистенту отключены. |
| `openclaw` | Для отправки через шлюз включи также `openclaw.enabled`. См. [настройку OpenClaw](docs/openclaw_RUS.md). |

Проверь установку из корня проекта. Обе команды выполняются без записи звука.

```bash
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python -m utils.doctor
```

Запусти один экземпляр Listener. Команда открывает микрофон.

```bash
.venv/bin/python main.py
```

Во втором терминале проверь готовность и открой историю для режима `codex`.

```bash
.venv/bin/python utils/listenerctl.py ready
.venv/bin/python utils/listenerctl.py status
.venv/bin/python -m utils.dialogues
```

Если `status` показывает `standby`, сначала скажи «Кодекс, говори».
Скажи «Кодекс, сколько будет семь плюс пять?». В браузере появятся вопрос и
итоговый ответ. Для остановки ручного запуска нажми `Ctrl+C` в первом терминале.

## Где читать разговор

**«Диалоги Listener»** обновляются примерно раз в секунду и позволяют искать
по прошлым разговорам, даже когда микрофон выключен. Голосовой сеанс отделён
от текущего чата IDE. Для нового разговора перезапусти Listener.

```bash
.venv/bin/python -m utils.dialogues --install
```

Эта команда добавляет ярлык в меню Linux. Чтобы его убрать, удали созданный
`listener-dialogues.desktop` по напечатанному пути. Если браузер не открылся,
запусти просмотр с `--no-browser`. Ссылка содержит временный ключ доступа.
[Где хранится история, как открыть её и что делать при сбое](docs/codex_RUS.md).

## Паузы и голосовые команды

После сигнала детектора речи об окончании фразы Listener ждёт **800 мс**
(`audio.buffer.post_roll_ms`). Если речь возобновится, вопрос останется целым.
Увеличение интервала даёт больше времени на паузу и задерживает ответ.
[Сравнить интервалы локально](docs/audio_RUS.md#проверка-пауз) можно без вызова Codex.

В режиме `normal` после обращения открывается окно внимания на **10 секунд**.
В это время SpeechGate пропускает продолжения разговора. Режимы и озвучка
управляются раздельно. Команды с именем выполняются локально.

| Скажи | Результат |
| --- | --- |
| «Кодекс, помолчи» | `mute` пропускает только обращения с именем в начале. |
| «Кодекс, отключись» | `standby` блокирует обычные фразы. Микрофон остаётся активным для локальных команд. |
| «Кодекс, говори» | Возврат в `normal`, в том числе из `standby`. |
| «Кодекс, отключи озвучку» | Ответы остаются в истории. Отправка вопросов продолжается. |
| «Кодекс, включи озвучку» | Возобновление голосовых ответов. |
| «Кодекс, стоп» | Прерывание текущего запроса Codex, очистка очереди и остановка речи. |

Проверить [режим SpeechGate](docs/stt_RUS.md) и озвучку можно из терминала.

```bash
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py speaker status
.venv/bin/python utils/listenerctl.py ready --json
```

## Как устроен Listener

```text
Микрофон → подавление эха и шума → WebRTC + Silero VAD → буфер речи
         → GigaAM → llm/input_text → SpeechGate → llm/accepted_phrase
         → Codex CLI → llm/assistant_reply → Speaker → Piper → динамики
                     ↘ журнал CLI → Диалоги Listener
```

- **Звук.** Для подавления эха Listener использует LiveKit и монитор
  PipeWire/PulseAudio. Команда `.venv/bin/python utils/list_devices.py --monitors`
  показывает источники. Для Windows есть [пример WASAPI](config/config.windows.example.json).
- **Распознавание.** `audio.stt.device="auto"` выбирает CUDA при наличии.
  Если видеопамяти не хватает, GigaAM повторяет попытку на CPU. Текущее
  устройство и потери очереди видны в `components.stt`.
- **Озвучка.** По умолчанию выбран Piper. Для нейронного синтеза и сохранения
  WAV см. [VoxCPM2 и CosyVoice3](docs/neural-tts_RUS.md). При одном Piper
  режим `speaker.file_render.backend="shared"` не создаёт WAV через API.
- **Управление.** [Пользовательская служба systemd](docs/service_RUS.md)
  запускает Listener из текущей копии. API слушает `127.0.0.1:18790`.
  Смена режимов сохраняется локально в `state/runtime_state.json`.

## Диагностика

| Наблюдение | С чего начать |
| --- | --- |
| Нет распознанных фраз | Проверь `components.audio` и `components.stt` в `ready --json`. См. [микрофон и AEC](docs/audio_RUS.md). |
| Вопрос есть, ответа нет | Проверь `components.codex_input.error` и `queue_depth`. См. [диагностику Codex](docs/codex_RUS.md#если-что-то-пошло-не-так). |
| Ответ виден, но его не слышно | Проверь `speaker status`, модель Piper и устройство вывода. См. [настройки озвучки](docs/neural-tts_RUS.md#голосовые-ответы-codex-и-piper). |
| После прерывания остался тихий звук | `.venv/bin/python utils/listenerctl.py speech_gate_reset` восстанавливает громкость, включает озвучку и возвращает `normal`. |

Для замера задержек включи `performance.enabled` в конфигурации и перезапусти
Listener. Установи `performance.include_text_preview=false`, чтобы исключить
фрагменты текста из метрик. В журнале службы найди этапы обработки.

```bash
journalctl --user -u listener.service -n 300 | grep -E 'perf\.(input|stt|speech_gate|speaker|summary)'
```

`queue_ms` показывает ожидание распознавания, `stt_ms` — время GigaAM.
В `perf.speech_gate` видно решение фильтра. В `stage=tts_segment` смотри
`synth_ms` и `playback_start_delay_ms`. Эти интервалы не включают ожидание
ответа Codex. После замера отключи `performance.enabled` и перезапусти Listener.

## Проверка изменений

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pytest -q
```

[Проверки перед выпуском](docs/release_RUS.md) · [Лицензия MIT](LICENSE)
