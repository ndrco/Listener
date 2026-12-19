# Проверки перед выпуском Listener

[English version](release.md) · [Установка и обновление](../INSTALL_RUS.md)

## Состав выпуска

- Проверь `git status --short` и `git diff --cached --check`. Просмотри список
  файлов в `git diff --cached --stat`. Веса, аудио, журналы CLI, ссылки на
  просмотр, локальные токены, рабочие отчёты, содержимое `state/` кроме
  `.gitkeep` и резервные копии остаются на машине.
- Сверь значения в [config/config.json](../config/config.json) с README,
  инструкциями установки и справочниками на обоих языках. Отдельно проверь
  провайдера, имена ассистента, длительность пауз и профили Python.
- Для заметок к выпуску зафиксируй изменения относительно предыдущего тега.
  При переходе с Whisper укажи новый снимок GigaAM, совместимость старых
  конфигураций с OpenClaw и явный выбор провайдера для новых установок.

## Автоматические проверки

Из корня чистой рабочей копии с подготовленным окружением Python 3.12
для CPU выполни команды без запуска микрофона.

```bash
.venv/bin/python -m utils.doctor --system
.venv/bin/python -m pip install -r requirements.txt -r requirements-test.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

[GitHub Actions](../.github/workflows/tests.yml) проверяет pull request и
отправку в `main` в контейнерах Ubuntu 24.04 и 26.04. В обоих случаях
используется профиль CPU без `faster-whisper`, `ctranslate2` и `openai-whisper`.
Для изменений CUDA или VoxCPM2 повтори проверки в соответствующем отдельном
[окружении](../INSTALL_RUS.md#2-python-312-и-профили). Зафиксируй, где
проверялся реальный вывод звука и где использовались тестовые замены.

## Проверка на машине с микрофоном

1. Подготовь модели и выполни `.venv/bin/python -m utils.gigaam_model --check`
   и `.venv/bin/python -m utils.doctor`. Проверь результат каждой команды.
2. При остановленном Listener проведи [локальную проверку пауз](audio_RUS.md#проверка-пауз).
   Убедись, что в тесте с короткой паузой фраза осталась целой и нет потерь
   очереди. Закрой тест перед запуском основного процесса.
3. Проверь выбранный маршрут. В `local` нет запросов к ассистенту.
   В `codex` проведи [два связанных запроса](codex_RUS.md#первый-разговор)
   с тестовым текстом. Проверь ответ, озвучку и обновление истории в браузере.
   Команда «Кодекс, стоп» должна прервать ответ, а следующая фраза — пройти.
4. Из другого терминала проверь состояние. Убедись, что в `ready --json`
   компоненты готовы, а в режиме `codex` показан `codex_input`.

   ```bash
   .venv/bin/python utils/listenerctl.py health
   .venv/bin/python utils/listenerctl.py ready --json
   .venv/bin/python utils/listenerctl.py status
   .venv/bin/python utils/listenerctl.py speaker status
   ```

5. После перезапуска Listener проверь начало нового разговора Codex и доступ
   к предыдущему. Верни исходные настройки режима и озвучки.
6. По мере доступности проверь [службу](service_RUS.md), [рендер WAV](neural-tts_RUS.md)
   и [OpenClaw](openclaw_RUS.md) с реальным шлюзом. Укажи в отчёте, какие
   интеграции не проверялись. Модульные тесты шлюза работают без OpenClaw.

## Публикация

Проверь коммит, прошедший проверки, и согласованную версию в
[speaker/__init__.py](../speaker/__init__.py). Посмотри существующие теги
через `git tag --sort=-v:refname`. Когда выпуск утверждён, задай `TAG`
с новым именем и `COMMIT` с полным хешем проверенного коммита.
Публикуй только этот тег.

```bash
git tag -a "${TAG:?}" "${COMMIT:?}" -m "Listener $TAG" &&
  git push origin "refs/tags/$TAG"
```
