# Установка

[English version](INSTALL.md)

Базовая установка использует Linux, PipeWire и Python 3.12. Голосовой диалог
ведёт Codex CLI. В разделе 3 описан и локальный режим. Раздел 7 нужен только для
установок с OpenClaw. Пример для Windows — `config/config.windows.example.json`.

Если Listener уже установлен, начни с [обновления](#обновление-существующей-установки).
Для первого запуска следуй разделам 1–5. Все пути указаны от корня проекта.

## Обновление существующей установки

1. Сохрани вне Git прежний `config/config.json` и цель ссылки `.venv`.
   Подготовь новое окружение Python 3.12 по разделу 2 в отдельном каталоге.
   Сохрани старое окружение и модели до проверки новой версии.
2. Обнови раздел `audio.stt` по [схеме GigaAM](docs/stt_RUS.md#настройки-audiostt).
   Удали старые поля Whisper, включая `model`, `download_root` и `compute_type`.
   Скачай и проверь снимок GigaAM по разделу 3. Для CPU укажи
   `speech_gate.model.device="cpu"`.
3. Явно выбери `assistant.provider`. Для [голосового диалога Codex](docs/codex_RUS.md)
   перенеси также `speech_gate.assistant_names` и проверь, что
   `events.llm.assistant_reply` отличается от тем входящих сообщений.
   Старые конфигурации без `assistant` используют OpenClaw.
4. Если в прежнем `audio.buffer` осталось `post_roll_ms=50`, для более длинных
   пауз задай `post_roll_ms=800` и `max_silence_ms=1000`. Проверь
   `queue_maxsize=8`. [Проверка пауз](docs/audio_RUS.md#проверка-пауз)
   работает без подключения к ассистенту.
5. Останови предыдущий экземпляр перед переключением окружения. Проверь
   `utils.doctor`, затем запусти Listener и проверь `ready --json`.
   При откате останови Listener, верни предыдущую версию кода, конфигурацию
   и окружение вместе, затем запусти снова.

## 1. Системные зависимости

Оставь штатный PipeWire. Установи библиотеки и средства сборки для WebRTC VAD.

```bash
sudo apt-get update
sudo apt-get install -y build-essential libportaudio2 libsndfile1 pulseaudio-utils \
  pipewire-bin ffmpeg ca-certificates jq
```

Для готовой сборки `sounddevice` достаточно `libportaudio2`. Пакет `portaudio19-dev`
нужен при сборке расширения, которое запрашивает `portaudio.h`.

## 2. Python 3.12 и профили

Выполняй команды из корня Listener. Выбери один способ создания окружения.
На Ubuntu 24.04 можно использовать системный Python 3.12.

```bash
sudo apt-get install -y python3.12-venv python3.12-dev
python3.12 -m venv .venv-py312-v1
```

Для Kubuntu 26.04 используй [uv](https://docs.astral.sh/uv/guides/install-python/).
Этот вариант также работает на Ubuntu 24.04. Системный `/usr/bin/python3` останется прежним.

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.venv-python"
uv python install 3.12 --no-bin
uv venv --seed --python 3.12 --managed-python .venv-py312-v1
```

Выбери один профиль. Каждый устанавливает GigaAM, SpeechGate, LiveKit, Piper и `rutextnorm`.
Для установки пакетов используй `python -m pip`. При прямом вызове `uv pip` дополнительный
индекс Torch может скрыть нужную версию `setuptools` на PyPI.

| Окружение | Файл зависимостей |
| --- | --- |
| CPU | `requirements.txt` |
| NVIDIA CUDA 12.8 | `requirements-cu128-py312.txt` |
| NVIDIA CUDA 12.8 + VoxCPM2 | `requirements-voxcpm2-cu128-py312.txt` |

```bash
. .venv-py312-v1/bin/activate
python -m utils.doctor --system
python -m pip install --upgrade pip
profile=requirements.txt
python -m pip install -r "$profile" -r requirements-test.txt
python -m pip check
python -m pytest -q
```

В примере выбран CPU. Для NVIDIA замени значение `profile` на нужный файл из таблицы.
`requirements-test.txt` нужен только для тестов. При первой установке после успешной
проверки создай ссылку `ln -s .venv-py312-v1 .venv`. Служба и Piper используют её.
При обновлении собирай окружение сразу в новом каталоге, запиши прежнюю цель
`readlink .venv` и останови службу перед переключением. Если `.venv` уже ссылка,
переключить её можно через `ln -sfn .venv-py312-v2 .venv`. Для отката верни прежнюю
цель той же командой. Существующий каталог `.venv` сохрани отдельно.

## 3. Локальные модели и проверка

```bash
.venv/bin/python -m utils.gigaam_model
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python utils/silero_vad_model_downloader.py
```

Первый вызов загружает недостающие файлы закреплённой версии
[GigaAM Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)
в `models/gigaam-multilingual-v2`. Проверка сверяет SHA-256 кода и весов без сети.
Укажи абсолютный `audio.stt.model_path`, если снимок общий с другой программой.
Окружения Python и память процессов остаются раздельными. По умолчанию Listener
работает с локальными файлами, выбирает CUDA при наличии или CPU, при нехватке
видеопамяти повторяет сегмент на CPU. На машине без GPU укажи для
`speech_gate.model.device` значение `cpu`.

Положи классификатор с токенизатором в `models/directed-ruElectra-small-fp16/`.
Для озвучки нужны `models/ru_RU-irina-medium.onnx` и `models/ru_RU-irina-medium.onnx.json`.
При отсутствии голоса можно временно отключить `speaker.enabled`. Для озвучки файлов
с Piper на основном канале установи профиль VoxCPM2 и задай
`speaker.file_render.backend="voxcpm2"`. Пути к весам и WAV описаны в
[инструкции по синтезу](docs/neural-tts_RUS.md). Старый профиль CosyVoice3
`requirements-unified-cu128-py312.txt` пока требует `openai-whisper`.

### Выбор ассистента

В [конфигурации репозитория](config/config.json) выбран `codex`. Для этого
режима установи [Codex CLI](https://developers.openai.com/codex/cli/) под
тем же пользователем, что и Listener. Выполни `codex login`, выбери ChatGPT
и проверь вход.

```bash
codex --version
codex login status
```

- **`codex`** отправляет текст принятых фраз отдельному сеансу CLI. В режиме
  `normal` запросы могут пройти без имени. Настройки, таймауты и границы
  доступа описаны в [руководстве по Codex](docs/codex_RUS.md).
- **`local`** оставляет распознавание, SpeechGate и локальный API без передачи
  текста ассистенту. Укажи `"provider": "local"` в `assistant` до запуска
  микрофона. Для этого режима CLI устанавливать не нужно.
- **`openclaw`** требует настройки из раздела 7.

### Проверка перед запуском

```bash
.venv/bin/python -m utils.doctor
```

Команда проверяет зависимости, модели, запись в `state/`, аудиосервер
и выбранного провайдера без захвата микрофона и запросов к модели.
При ошибке возвращается код 1. Проверь строки `FAIL`. Для классификатора
SpeechGate нужны `config.json`, `model.safetensors` или `pytorch_model.bin`
и `tokenizer.json` или `vocab.txt` в каталоге `speech_gate.model.path`.

## 4. Аудиоустройства

Посмотри список устройств и источников PipeWire/PulseAudio.

```bash
.venv/bin/python utils/list_devices.py
```

Для выбора источника эхоподавления выведи только мониторы.

```bash
.venv/bin/python utils/list_devices.py --monitors
```

В Linux для автоматического выбора монитора текущего вывода в
`config/config.json` используется следующий фрагмент.

```json
{
  "audio": {
    "processing": {
      "aec": {
        "enabled": true,
        "playback_source": "loopback",
        "loopback_backend": "auto",
        "loopback_source_name": "@DEFAULT_MONITOR@"
      }
    }
  }
}
```

Для проверки уровня микрофона запусти измерение на 10 секунд.

```bash
.venv/bin/python utils/meter_fast.py --duration 10
```

Для проверки эхоподавления запусти измерение на 30 секунд.

```bash
.venv/bin/python utils/AEC_meter.py --aec --pulse \
  --mic-source @DEFAULT_SOURCE@ \
  --loopback-source @DEFAULT_MONITOR@ \
  --duration 30
```

## 5. Запуск Listener

Убедись, что служба и другой экземпляр Listener не используют микрофон.
Если хочешь сначала проверить распознавание и паузы без отправки текста,
выполни [локальный тест](docs/audio_RUS.md#проверка-пауз) и закрой его.

```bash
.venv/bin/python main.py
```

В другом терминале проверь готовность, режим и озвучку.

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready --json
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py speaker status
```

Для `codex` открой `.venv/bin/python -m utils.dialogues` и проведи
[первый разговор](docs/codex_RUS.md#первый-разговор). Для `local`
ожидается отсутствие ответов ассистента. Останови ручной запуск через
`Ctrl+C` перед установкой службы.

## 6. Установка как службы

После успешной ручной проверки останови `main.py`. Если хочешь запускать
Listener при входе в Linux, установи пользовательскую службу из корня
проекта. Параметр `--start` также запускает её сразу. Для пробного запуска
без автозапуска добавь `--no-enable` при первой установке.

```bash
.venv/bin/python utils/install_user_service.py --start
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready --json
```

Дождись загрузки моделей перед проверкой готовности. Если служба не
запустилась, посмотри `journalctl --user -u listener.service -n 80`.
Для остановки и отключения автозапуска выполни
`systemctl --user disable --now listener.service`. [Инструкция для systemd](docs/service_RUS.md)
описывает предварительный просмотр, восстановление звука, перезапуск и удаление.

## 7. Дополнительная интеграция OpenClaw

Пропусти этот раздел для `codex` и `local`. Для отправки через OpenClaw
выбери `assistant.provider="openclaw"` и `openclaw.enabled=true`.
Настрой шлюз и проверь соответствие `openclaw.session_key` и
`speaker.gateway.session_key`. См. [подключение и установку навыков](docs/openclaw_RUS.md).

## 8. Тесты

```bash
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Ожидаемый результат: пройден весь набор тестов.
