# Установка

[English version](INSTALL.md)

Базовая установка использует Linux, PipeWire и Python 3.12. Голосовой диалог
ведёт Codex CLI. В разделе 3 описан и локальный режим. Раздел 7 нужен только для
установок с OpenClaw. Пример для Windows — `config/config.windows.example.json`.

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

В `config/config.json` выбран `assistant.provider="codex"`. Установи
[Codex CLI](https://developers.openai.com/codex/cli/) и выполни в терминале
того же пользователя, под которым работает Listener

```bash
codex --version
codex login status
.venv/bin/python -m utils.doctor
```

Если вход ещё не выполнен, запусти `codex login` и выбери ChatGPT.
Если команда недоступна службе, пропиши абсолютный путь в `assistant.codex_command`.
Проверена версия CLI 0.146.0. Диагностика проверяет локальную авторизацию,
библиотеки, веса, права на `state/` и аудиосервер без записи и отправки запросов модели.
При ошибке возвращается код 1.

- **`codex`** передаёт текст принятых фраз в [`codex exec`](https://learn.chatgpt.com/docs/non-interactive-mode)
  через stdin. При первом обращении создаётся отдельный диалог. До перезапуска
  Listener продолжает его по точному ID. CLI может сохранять историю на диске.
  История открытого чата IDE не используется. Для отключения отправки текста
  выбери `local` до запуска микрофона.
- **`local`** оставляет распознавание, SpeechGate и локальный API. Пересылка
  ассистенту выключена. Доступность файлового синтеза зависит от настроек TTS.
- **`openclaw`** включает отдельный путь из раздела 7. Для обратной совместимости
  старые конфиги без секции `assistant` используют прежнюю схему.

Listener запускает Codex из временного каталога в режиме `read-only`, без
пользовательского `config.toml`. Для каждого голосового запроса отключены
команды оболочки, снимок её окружения, веб-поиск, приложения, плагины и хуки.
Это сокращает время запуска и действует только в процессе CLI, который создал Listener.
В режиме SpeechGate `normal` фразы могут уходить в Codex без обращения по имени.
В течение 10 секунд после принятого запроса фильтр также пропускает продолжение разговора.
По умолчанию
`assistant.timeout_s=120`. Только финальный ответ поступает в `llm/assistant_reply`.
«Кодекс, стоп» прерывает локальный процесс, очищает очередь и останавливает речь.
Выключение озвучки оставляет пересылку включённой. При ошибке Listener не повторяет
фразу автоматически и не отправляет её другому провайдеру.

## 4. Аудиоустройства

Перечислите все аудиоустройства и источники PipeWire/PulseAudio:

```bash
.venv/bin/python utils/list_devices.py
```

Список только кандидатов на monitor/loopback:

```bash
.venv/bin/python utils/list_devices.py --monitors
```

Для Linux AEC `config/config.json` может использовать псевдонимы источника
Pulse/PipeWire:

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

Быстрая проверка микрофона:

```bash
.venv/bin/python utils/meter_fast.py --duration 10
```

Проверка AEC:

```bash
.venv/bin/python utils/AEC_meter.py --aec --pulse \
  --mic-source @DEFAULT_SOURCE@ \
  --loopback-source @DEFAULT_MONITOR@ \
  --duration 30
```

## 5. Запуск Listener

```bash
.venv/bin/python main.py
```

В другом терминале проверьте API локального управления:

```bash
curl -s http://127.0.0.1:18790/ | jq
curl -s http://127.0.0.1:18790/speech-gate/status | jq
curl -s http://127.0.0.1:18790/speaker/status | jq
```

Переключите SpeechGate во временный режим общения:

```bash
.venv/bin/python utils/listenerctl.py chatty --ttl 60
```

Вернитесь в нормальное состояние:

```bash
.venv/bin/python utils/listenerctl.py normal
```

Проверьте состояние выполнения Speaker:

```bash
.venv/bin/python utils/listenerctl.py speaker status
```

## 6. Установка как службы

Запустите Listener вручную один раз, прежде чем устанавливать его в качестве службы. Это
значительно упрощает просмотр ошибок аудиоустройства, модели и конфигурации ассистента
непосредственно в терминале.

После успешной ручной smoke-проверки установите службу Linux `systemd --user` для
текущего checkout:

```bash
.venv/bin/python utils/install_user_service.py
systemctl --user start listener.service
```

Проверьте работоспособность и готовность:

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

Следите за журналами:

```bash
journalctl --user -u listener.service -f
```

Корректно остановите работающую службу:

```bash
.venv/bin/python utils/listenerctl.py stop --reason manual
```

Полный рабочий процесс службы, включая запуск при входе в систему, перезапуск, удаление,
пользовательские пути checkout и строгий режим запуска, см. в
[docs/service_RUS.md](docs/service_RUS.md).

Изменения режима выполнения сохраняются в `state/runtime_state.json` на установленном
компьютере. Свежие выпуски не включают этот файл, поэтому новая установка начинается с
`config/config.json`.

## 7. Дополнительная интеграция OpenClaw

Listener отправляет принятые фразы на OpenClaw через:

```bash
openclaw gateway call chat.send
```

Минимальная конфигурация:

```json
{
  "assistant": {"provider": "openclaw"},
  "openclaw": {
    "enabled": true,
    "command": "openclaw",
    "source_topic": "llm/accepted_phrase",
    "session_key": "main"
  }
}
```

Установите входящие в комплект навыки OpenClaw:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
mkdir -p "$OPENCLAW_WORKSPACE/skills"
for skill in listener-control listener-speaker-off listener-tts-file; do
  rm -rf "$OPENCLAW_WORKSPACE/skills/$skill"
  cp -R "openclaw/skills/$skill" "$OPENCLAW_WORKSPACE/skills/"
done
```

Добавьте локальные примечания Listener к OpenClaw `TOOLS.md`:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
cat >> "$OPENCLAW_WORKSPACE/TOOLS.md" <<EOF

### Listener
- LISTENER_HOME=$(pwd)
- Control URL: http://127.0.0.1:18790
- Use: $OPENCLAW_WORKSPACE/skills/listener-control/scripts/listener-control
EOF
```

Запустите команду из корня репозитория Listener, чтобы в `LISTENER_HOME` был записан
текущий путь проекта. Скрипт навыка также проверяет переменные окружения,
Listener `config/config.json` и общим локальным путям.

При желании добавьте короткое постоянное примечание к OpenClaw `AGENTS.md`, чтобы агент
распознавал, что некоторые сообщения чата могут поступать от Listener в виде голосовых
расшифровок:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
cat >> "$OPENCLAW_WORKSPACE/AGENTS.md" <<'EOF'

## Listener Voice Input

Some messages may come from Listener as voice transcripts through OpenClaw
chat.send. When the user asks to change listening behavior, use the
listener-control skill: chatty for conversation mode, mute for name-only mode,
standby only with TTL, and normal to return to default filtering. For disabling
spoken replies, use listener-speaker-off or `listener-control speaker off`.
EOF
```

После этого OpenClaw может использовать навык `listener-control` для таких фраз, как:

- "включить режим разговора" -> `chatty --ttl 600`
- "тихий режим" -> `mute`
- "не слушать пять минут" -> `standby --ttl 300`
- «вернуться к обычному режиму прослушивания» -> `normal`
- "включить активное прослушивание" -> `chatty --ttl 600`
- "выключить активное прослушивание" -> `mute`

При постоянном бэкенде VoxCPM2 или CosyVoice3 навык `listener-tts-file` позволяет
OpenClaw сохранять текст в WAV через уже существующий worker Listener. Для поиска
локального пути, URL и токена он использует установленный helper `listener-control`.
См. [docs/neural-tts_RUS.md](docs/neural-tts_RUS.md#создание-wav-без-второго-tts-процесса).

Listener также автоматически считывает имя помощника OpenClaw из файла идентификации
области OpenClaw `IDENTITY.md`. Поддерживаемые ключи: `Name:` и `Имя:`.

Голосовые ответы также зависят от событий чата шлюза OpenClaw. Здоровое состояние – это:

- шлюз OpenClaw доступен по адресу `speaker.gateway.url`;
- `listenerctl speaker status` показывает `agent=running gateway=connected`;
- нет поля `error=...` в выводе состояния.

## 8. Тесты

```bash
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Ожидаемый результат: пройден весь набор тестов.
