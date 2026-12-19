# Listener как пользовательская служба

[English version](service.md)

Listener следует запускать как foreground-процесс Python под контролем systemd. Используйте
пользовательскую службу в Linux, поскольку Listener нужен доступ к микрофону
пользователя, сеансу PipeWire/PulseAudio и окружению выбранного ассистента.

## Перед установкой

Собери [окружение Python 3.12](../INSTALL_RUS.md), создай ссылку `.venv`
на проверенный каталог и подготовь модели. Проверь `config/config.json`
для пользователя, от которого будет работать служба.

- `audio.input.device_index` выбирает микрофон, а
  `audio.processing.aec.loopback_source_name` — монитор вывода.
- Для машины без GPU оставь `audio.stt.device="auto"` и выбери
  `speech_gate.model.device="cpu"`.
- Подготовь голос Piper или временно задай `speaker.enabled=false`.
- Для `assistant.provider="codex"` проверь `codex login status`.
  Для работы без отправки текста выбери `local`. Настройки шлюза
  относятся только к [OpenClaw](openclaw_RUS.md).

Проверь модели и зависимости без записи с микрофона.

```bash
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python -m utils.doctor
```

Выполни первый запуск вручную, если Listener ещё не запущен.

```bash
.venv/bin/python main.py
```

В другом терминале:

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

Остановите ручной процесс с помощью `Ctrl+C` или:

```bash
.venv/bin/python utils/listenerctl.py stop --reason smoke-test
```

## Установка

Самый простой путь — скрипт установки. Он считывает встроенный шаблон, перезаписывает
его для текущего checkout, устанавливает в `~/.config/systemd/user`,
перезагружает systemd и включает службу:

```bash
.venv/bin/python utils/install_user_service.py
```

Запустите сразу во время установки:

```bash
.venv/bin/python utils/install_user_service.py --start
```

Просмотрите сгенерированный unit-файл, ничего не записывая:

```bash
.venv/bin/python utils/install_user_service.py --dry-run
```

Установщик заменяет `@PROJECT_ROOT@` в `deploy/systemd/listener.service`
абсолютным путём и заключает пути команд в кавычки. Чтобы проверить unit до установки,
запиши вывод в отдельный временный каталог

```bash
unit_dir=$(mktemp -d)
.venv/bin/python utils/install_user_service.py --dry-run > "$unit_dir/listener.service"
systemd-analyze --user verify "$unit_dir/listener.service"
```

## Запуск

```bash
systemctl --user start listener.service
systemctl --user status listener.service
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

`health` проверяет API управления. В `ready --json` раздел `components.audio`
показывает состояние захвата и AEC, `components.stt` — устройство, ошибку и очередь
распознавания. Если три секунды нет кадров даже в тишине, Listener делает до трёх
попыток открыть микрофон. Пока захвата нет, готовность снимается. В строгом режиме
после исчерпания попыток процесс завершается с ошибкой и systemd перезапускает его.
`monitor_unavailable` означает, что AEC не получает звук текущего выхода.
В режиме Codex раздел `components.codex_input` показывает занятость, очередь и
ошибки запросов. `started` означает успешную локальную проверку CLI при запуске.
Успешность обращения к модели проверяется только при запросе.
В режиме OpenClaw соединение со шлюзом проверяй
отдельно через `utils.doctor` и журнал.

Если `ready` печатает `listener=not_ready`, проверьте список компонентов и последнюю
ошибку:

```bash
.venv/bin/python utils/listenerctl.py ready --json
```

## Журналы

```bash
journalctl --user -u listener.service -f
```

Listener пишет в stdout/stderr, а journald собирает и ротирует журнал.

## Остановить и перезапустить

Выбери действие по задаче. Команды в таблице независимы.

| Задача | Команда | Что произойдёт |
| --- | --- | --- |
| Применить настройки микрофона, пауз, модели или ассистента | `systemctl --user restart listener.service` | Процесс заново прочитает `config/config.json`. В режиме Codex следующий запрос начнёт новый диалог. |
| Восстановить громкость после прерывания | `systemctl --user reload listener.service` | Выполняется `speech_gate_reset`. Сохраняются текущий процесс и контекст Codex. |
| Освободить микрофон | `systemctl --user stop listener.service` | Служба остановится. Запустить её снова можно командой `systemctl --user start listener.service`. |

`reload` возвращает SpeechGate в `normal`, включает озвучку, прерывает
воспроизведение и восстанавливает громкость. В PipeWire/WirePlumber
используются сохранённые уровни из `state/ducking_state.json`.
Для ручного запуска ту же операцию выполняет
`.venv/bin/python utils/listenerctl.py speech_gate_reset --reason manual`.
Изменения файла конфигурации вступают в силу после `restart`.

`ExecStop` вызывает `listenerctl stop`. Если процесс уже остановился через
`/shutdown`, ошибка этой команды игнорируется. После `TimeoutStopSec` systemd
завершит оставшийся процесс.

### Диалоги Codex при запуске службы

Шаблон [listener.service](../deploy/systemd/listener.service) задаёт
`PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin`. Если терминал находит
`codex` в другом каталоге, укажи путь из `command -v codex` в
`assistant.codex_command` и перезапусти службу. Проверь
`.venv/bin/python utils/listenerctl.py ready --json` и `components.codex_input`.

Открой [«Диалоги Listener»](codex_RUS.md) от того же пользователя и с тем же
`CODEX_HOME`, что и у службы. Просмотр запускается отдельно и не включает
микрофон. История предыдущего разговора остаётся доступной после перезапуска.

## Строгий запуск

По умолчанию Listener сохраняет существующее поведение запуска в режиме best effort.
Чтобы запуск службы завершался сбоем при невозможности запустить критический
компонент, включите это в `config/config.json`:

```json
{
  "service": {"strict_startup": true}
}
```

Критические компоненты включают захват звука, STT, SpeechGate, выбранный канал ассистента и
Speaker при `speaker.enabled=true`.

Режим SpeechGate и состояние озвучки сохраняются в `state/runtime_state.json`.
После перезапуска могут восстановиться `standby` и выключенная озвучка.
Проверь `listenerctl.py status` и `listenerctl.py speaker status`. Этот файл
создается Listener на установленном компьютере и намеренно не поставляется в выпусках.

Рекомендуемое внедрение:

```bash
.venv/bin/python utils/listenerctl.py ready
systemctl --user restart listener.service
journalctl --user -u listener.service -n 80
```

## Удаление

```bash
systemctl --user disable --now listener.service
rm ~/.config/systemd/user/listener.service
systemctl --user daemon-reload
```

## Поиск неисправностей

- `connection_failed` из `listenerctl`: служба не запущена, произошел сбой при запуске
  или `control.host`/`control.port` отличается от значения по умолчанию.
- `listener=not_ready`: процесс активен, но один или несколько критических компонентов
  вышли из строя. Используйте `listenerctl ready --json` и `journalctl`.
- Нет микрофонного входа: запустите `utils/list_devices.py`, затем установите
  `audio.input.device_index` или устройство ввода системы по умолчанию.
- Нет голосовых ответов: проверьте пути `speaker.enabled`, Piper и `listenerctl speaker
  status`.
- При ошибке `codex_input` проверь путь к CLI, `codex login status` и журнал службы.
- Если выбран OpenClaw и он не получает фраз, проверьте режим `speech_gate`, настройки шлюза OpenClaw и
  `listenerctl ready`.
