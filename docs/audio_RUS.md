# Подсистема аудио

[Исходный документ](audio.md)

Этот документ описывает назначение и устройство аудио-подсистемы проекта: от захвата PCM-кадров с микрофона до их обработки, возможного сохранения и интеграции с остальными компонентами. Конфигурация подсистемы находится в разделе `audio` файла `config/config.json` и дублируется в `core.config.cfg`.

Все топики событий, которые публикует аудио-подсистема, вынесены в секцию `events.audio` файла `config/config.json` и доступны в рантайме через `cfg.events.audio.*`. Значения, приведённые ниже (например `audio/raw_frame`), описывают значения по умолчанию.

## Захват входа

### `audio.microphone.MicrophoneStream`

`MicrophoneStream` — асинхронный контекстный менеджер, который использует backend `sounddevice` (или совместимый) для чтения PCM-аудио с выбранного устройства ввода. Каждый полученный блок публикуется во внутреннюю очередь и в системную шину событий (`core.bus.EventBus`) в виде события `cfg.events.audio.raw_frame` (по умолчанию `audio/raw_frame`). Это событие несёт сам кадр (`bytes`), частоту дискретизации и количество каналов, что позволяет другим подсистемам подписываться на «сырое» аудио без прямой зависимости от микрофона.

Параметры конструктора берут значения по умолчанию из `cfg.audio.input` и могут быть переопределены:

* `input_sample_rate` — частота дискретизации входного потока (Гц, по умолчанию берётся из `cfg.audio.input.input_sample_rate`);
* `chunk_size` — размер блока/буфера в сэмплах;
* `channels` — количество каналов (по умолчанию моно);
* `device_index` — индекс устройства `sounddevice` (или `None` для выбора по умолчанию);
* `queue_maxsize` — ограничение на размер буфера перед выдачей в `async for`.

Дополнительно в конфигурации доступен ключ `audio.input.output_sample_rate`, позволяющий задать выходную частоту (например, для ресемплинга перед дальнейшей обработкой). Если значение указано как `null` или пустая строка, обработка использует входную частоту. Когда выходная частота ниже входной, `AudioProcessor` применяет многофазный низкочастотный фильтр и аккуратно понижает частоту сразу после AEC, чтобы последующие этапы работали уже с новым семплингом.

Эти же ключи доступны напрямую в `config/config.json` и позволяют настроить захват без изменения кода.

## Обработка аудио

<details>
<summary>Схема обработки аудио</summary>

```
+-----------------------------+
| AudioProcessor              |
+-----------------------------+

Core stream:
  Input PCM (int16, SR_in, CH_in)
            |
            v
  [AEC: Acoustic Echo Canceller]
    - removes speaker echo (near-end cleaned)
    - LiveKit APM, 10 ms frames
    - stream_delay_ms = HINT for AEC3
    - optional APM flags: NS / HPF / AGC
            |
            v
  [Resampler (optional)]
    - if SR_out < SR_in -> downsample
    - align to output_sample_rate
            |
            v
  [High-Pass / DC-block]
    - remove DC offset and sub-100 Hz rumble
    - configurable cutoff (~100 Hz)
            |
            v
  [Noise Suppression]
    - suppresses background noise
    - local NoiseSuppressor config (frame_ms, etc.)
            |
            v
  [VAD: Voice Activity Detection]
    - energy gate (RMS -> dBFS threshold)
    - WebRTC VAD (10/20/30 ms frames)
    - Silero VAD escalation (hybrid mode)
    - segmentation: min_speech/ms, min_silence/ms,
      pad/ms, hangover/ms
            |
            v
  [AGC: Automatic Gain Control]
    - target_level_dbFS, max_gain_db
    - limiter (attack/release), headroom
    - applied AFTER VAD/NS
            |
            v
  Output: ProcessedAudioFrame
    - data (PCM), sample_rate, channels
    - voice_detected, vad_probability, stats
    - publishes `cfg.events.audio.processed_frame`

Side event:
  VAD publishes `cfg.events.audio.voice_activity`

Far-end (playback) sources -> AEC.submit_farend():
  - Event Bus topic `cfg.events.audio.playback_frame`  -> PCM -> AEC
  - Windows WASAPI Loopback (sounddevice, loopback) -> PCM -> AEC
  - Linux PipeWire/PulseAudio monitor source (`parec` or sounddevice input) -> PCM -> AEC
  - Manual feed (submit_playback(bytes))     -> PCM -> AEC
```

</details>


Основной обработчик расположен в `audio.processing.AudioProcessor`. Старое имя `WindowsAudioProcessor` сохранено как alias для обратной совместимости. Обработчик принимает входящие блоки PCM (например, от `MicrophoneStream`) и применяет к ним цепочку нормализации, расчёта голосовой активности и вспомогательной статистики. Поведение управляется конфигурацией `cfg.audio.processing`.
Результатом обработки является объект `ProcessedAudioFrame`, содержащий:
* `data` — обработанные PCM-данные (байты);
* `sample_rate` — частота дискретизации (Гц);
* `channels` — количество каналов;
* `voice_detected` — итоговое состояние VAD для кадра с учётом hangover;
* `timestamp` — временная метка кадра (в секундах от эпохи);
* `vad_probability` — итоговый скор/вероятность VAD;
* `vad_speech_frames` / `vad_total_frames` — число сработавших и всех VAD-подкадров;
* `voice_active_duration` — длительность текущего голосового сегмента (в секундах);
* `webrtc_probability` — вклад WebRTC VAD;
* `silero_probability` — вклад Silero VAD;
* `silero_invocations` — был ли вызван Silero на этом кадре.

После обработки каждый кадр публикуется в шину событий как
`cfg.events.audio.processed_frame` (по умолчанию `audio/processed_frame`).
Payload события дополнительно содержит `voice_activity` как alias для
`voice_detected` и `segment_duration` для текущего сегмента речи.

Если включена публикация голосовой активности (`audio.processing.vad.publish_voice_activity`), также генерируется событие `cfg.events.audio.voice_activity` с полями `active`, `timestamp`, `vad_probability`, `vad_speech_frames`, `vad_total_frames`, `webrtc_probability`, `silero_probability`, `silero_invocations`, `voice_active_duration` и `segment_duration`.

### Акустическое эхоподавление (AEC)

`AudioProcessor` может использовать LiveKit AudioProcessingModule для акустического эхоподавления. Опция управляется узлом `audio.processing.aec` в конфигурации и по умолчанию отключена, чтобы не требовать зависимости `livekit` и не потреблять дополнительные ресурсы. При включении AEC ожидает монофонический поток 16 кГц (или совместимый с LiveKit) и последовательность far-end кадров, источник которых задаётся параметром `playback_source`: `event_bus`, `manual` или `loopback`.

Основные ключи настроек:

* `enabled` — включает или выключает AEC.
* `frame_duration_ms` — размер кадра, с которым работает LiveKit APM (10 мс по умолчанию).
* `stream_delay_ms` — задержка между far-end и near-end потоками; её важно подобрать под задержку звукового тракта.
* `noise_suppression`, `high_pass_filter`, `auto_gain_control` — опциональные флаги встроенных модулей LiveKit. По умолчанию они отключены, чтобы не конфликтовать с уже используемыми в пайплайне фильтрами.
* Far-end кадры берутся из топика `cfg.events.audio.playback_frame` (настраивается в разделе `events` конфигурации). Эта связка используется, когда `playback_source` установлен в `event_bus`.
* `playback_source` — выбор источника far-end аудио: `event_bus` (подписка на топик из `cfg.events.audio.playback_frame`), `loopback` (автоматический захват системного звука) или `manual` для ручной передачи через `submit_playback`.
* `loopback_backend` — backend loopback-захвата: `auto`, `wasapi`, `pipewire`, `pulse`, `sounddevice_monitor`. В `auto` Windows использует WASAPI; на Linux Listener предпочитает PipeWire/Pulse source через `parec`, а при необходимости может искать monitor/source-устройство через `sounddevice`.
* `loopback_device_index` — индекс loopback-устройства. На Windows это устройство воспроизведения для WASAPI loopback; на Linux это input-устройство monitor/source из PipeWire/PulseAudio.
* `loopback_source_name` — имя PipeWire/PulseAudio source для Linux loopback-захвата. Поддерживаются алиасы `@DEFAULT_MONITOR@` и `@DEFAULT_SOURCE@`.
* `loopback_device_name_contains` — необязательная подстрока для автопоиска Linux monitor-устройства.
* `loopback_frame_duration_ms` — размер кадра loopback-потока; если не задан, используется окно AEC.

AEC выполняется перед высокочастотным фильтром, шумоподавлением и AGC. Если LiveKit недоступен или инициализация завершается ошибкой, пайплайн автоматически возвращается к прежнему поведению без AEC.

На Linux сначала посмотрите доступные monitor-источники:

```bash
python3 utils/list_devices.py --monitors
```

Если хотите захват именно по имени Pulse/PipeWire source, оставьте
`audio.processing.aec.loopback_source_name="@DEFAULT_MONITOR@"` или укажите
конкретное имя source. Если хотите принудительно использовать sounddevice
monitor, задайте `audio.processing.aec.loopback_device_index`.

Если loopback-источник не найден или не открылся, пайплайн продолжит работать
без loopback-захвата и напишет предупреждение в лог. Для запуска без AEC
установите `audio.processing.aec.enabled=false`.

Для OpenClaw на Linux обычно достаточно:

```json
{
  "openclaw": {
    "enabled": true,
    "command": "openclaw"
  }
}
```

Если OpenClaw не нужен, установите `openclaw.enabled=false`.

Windows-специфичный пример с WSL-командой OpenClaw и WASAPI loopback лежит в
`config/config.windows.example.json`.

### Высокочастотный фильтр и удаление DC-смещения

Перед шумоподавлением и AGC включён простейший высокочастотный фильтр первого порядка `DCBlockingHighPass`, устраняющий дрейф нулевой линии и подчёркивающий речь. Его параметры находятся рядом с настройками AGC:

* `audio.processing.highpass.enabled` — включает или выключает фильтр (по умолчанию `true`).
* `audio.processing.highpass.cutoff_hz` — частота среза в герцах; значения 80–120 Гц хорошо подходят для человеческой речи, но при необходимости можно уменьшить её до 0 (для полного отключения HPF).

Фильтр стабилизирует RMS-уровень перед дальнейшей обработкой, снижая низкочастотный гул и выравнивая чувствительность VAD.

### Шумоподавление

Модуль шумоподавления (`audio.processing.noise_suppression.NoiseSuppressor`) встроен в `AudioProcessor` и запускается до стадий VAD и AGC. Он работает с короткими окнами RMS, адаптивно отслеживая фоновый уровень и ослабляя шум без тяжёлых спектральных преобразований, что удерживает нагрузку на CPU минимальной.

Настройки находятся в `audio.processing.noise_suppression`:

* `enabled` — включает или выключает блок;
* `frame_duration_ms` — длина анализируемого окна в миллисекундах (минимум 5 мс); увеличение значения делает реакцию более плавной и снижает частоту пересчётов;
* `energy_threshold_ratio` — отношение энергии кадра к шумовому фону, при котором фрагмент считается речью;
* `suppression_factor` — насколько агрессивно вычитается шумовой уровень при вычислении усиления (1.0–1.5 дают мягкое подавление, более высокие значения сильнее приглушают фон);
* `noise_learning_rate` — скорость обучения шумовой оценки на тихих участках (0…1); значения около 0.9–0.98 обеспечивают плавную адаптацию без скачков;
* `noise_release_rate` — скорость возврата шумового порога при появлении речи; малые значения снижают риск «затягивания» речи в шум;
* `gain_smoothing` — сглаживание коэффициента усиления между окнами (0…0.999), уменьшающее эффект «насоса»;
* `min_gain` — нижняя граница ослабления, предотвращающая полное зануление сигнала.

Алгоритм не создаёт больших буферов и не требует сторонних библиотек. При необходимости можно увеличить `frame_duration_ms` и `gain_smoothing`, чтобы дополнительно снизить количество пересчётов ценой более инерционной реакции.

### Voice Activity Detection (VAD)

Секция `audio.processing` управляет поведением гибридного VAD (WebRTC + Silero) и сопутствующей логикой публикации событий.

* `enabled` — глобальное включение блока обработки.
* `audio.processing.vad.enabled` — включает/отключает работу VAD.
* `audio.processing.vad.pipeline` — выбирает режим обработки: `"hybrid"` (по умолчанию, каскад WebRTC → Silero), `"webrtc"` (только классический VAD) или `"silero"` (только нейросетевая модель).
* `audio.processing.vad` — вложенный раздел с настройками детектора, включающий:
  * `mode` — режим чувствительности WebRTC VAD (0–3, где 3 самый агрессивный).
  * `frame_duration_ms` — размер окна VAD в миллисекундах (10, 20 или 30).
  * `energy_threshold_db` — порог энергетического гейта до вызова VAD.
  * `hangover_ms` — длительность удержания состояния «есть голос» после последнего срабатывания; пока не истечёт указанное время, VAD продолжает возвращать `True` и откладывает публикацию события `active=False`.
  * `active_republish_interval_ms` — как часто при длинных фрагментах речи повторно публиковать событие `active=True`; помогает потребителям VAD-событий получать актуальные «пульсы» активности. Если значение не задано, равно нулю или пустой строке, используется `hangover_ms` как дефолтный интервал.
  * `publish_voice_activity` — публиковать ли события о голосовой активности.
  * `probability_threshold` — минимальная вероятность голоса, применяемая при расчёте детекта; кадры ниже порога обнуляются и не участвуют в накоплении сегмента.
  * `min_speech_duration_ms` — минимальная длительность речи для детекта.
  * `min_silence_duration_ms` — минимальная длительность тишины для завершения сегмента.
  * `speech_pad_ms` — запас (пэддинг) по краям сегмента речи.

VAD накапливает результаты `webrtcvad.is_speech` покадрово, поэтому короткие одиночные импульсы меньше `vad.min_speech_duration_ms` не активируют состояние «голос». Активный сегмент продолжается до тех пор, пока суммарная тишина не превысит `vad.min_silence_duration_ms`. При публикации событий и расчёте `voice_active_duration`/`segment_duration` используется пэддинг `vad.speech_pad_ms`: начало сегмента сдвигается назад на указанное значение (но не раньше нулевой отметки), а завершение — вперёд. Таким образом, отчёты о голосовой активности отражают фактическую длительность сегмента с учётом защитных полей по краям.

#### Гибридный конвейер WebRTC + Silero

Гибридный режим (`audio.processing.vad.pipeline="hybrid"`) объединяет достоинства двух подходов:

1. Каждый приходящий блок PCM проходит энергетический гейт `vad.energy_threshold_db`. Если уровень ниже порога, кадр сразу считается тишиной.
2. Допустимый по уровню звук разбивается на окна длиной `vad.frame_duration_ms` и анализируется WebRTC VAD (если библиотека доступна). Итоговая вероятность речи — отношение срабатываний к числу окон, дополнительно фильтруемое порогом `vad.probability_threshold`.
3. Если WebRTC отключён или даёт неопределённый результат, включается Silero. Аудио кадры буферизуются, усредняясь в окно длиной `vad.silero_cadence_ms` (или `vad.frame_duration_ms`, если cadence не задан), а также дожидаясь `vad.silero_min_activation_duration_ms`, чтобы модель видела достаточно длинный контекст. После накопления буфер передаётся в Silero, и его вероятность речи становится итоговой.
4. Полученное состояние (`True/False`) поступает в логику публикации, учитывающую минимальную длительность речи и тишины, пэддинг и hangover.

Если требуется использовать только один из детекторов, настройте `audio.processing.vad.pipeline`:

* `"webrtc"` — процессор ограничится библиотекой WebRTC. Silero не загружается и не вызывается, даже если пути к модели заданы.
* `"silero"` — все решения принимает Silero. WebRTC игнорируется, что полезно, когда требуется консистентная нейросетевая оценка или библиотека `webrtcvad` недоступна.

##### Ключи конфигурации гибридного VAD

* `webrtc_escalation_low_threshold` (по умолчанию `0.35`) — нижняя граница доверия к WebRTC. Если вероятность опускается ниже, сегмент принудительно считается тишиной и Silero не вызывается, что экономит ресурсы на явно пустых участках.
* `webrtc_escalation_high_threshold` (по умолчанию `0.85`) — верхняя граница уверенности WebRTC. Значение выше порога фиксирует голос без запуска Silero. Интервал между низким и высоким порогом — зона неопределённости, в которой можно эскалировать к Silero.
* `vad.silero_cadence_ms` (по умолчанию `null`, что приводит к использованию `vad.frame_duration_ms`) — длина окна усреднения/кадрового шага для накопления аудио перед вызовом Silero. Чем больше cadence, тем реже выполняются обращения к модели и тем крупнее получаются батчи.
* `vad.silero_min_activation_duration_ms` (по умолчанию `60.0`) — минимальная суммарная длительность аудио в буфере, необходимая для запуска Silero.
* `vad.silero_device` (по умолчанию `null`, что эквивалентно `"cpu"`) — явный выбор устройства выполнения Silero (`"cpu"`, `"cuda:0"`, `"mps"` и т. п.).

##### Ресурсопотребление и тюнинг

По умолчанию гибрид работает в CPU-режиме: WebRTC полностью CPU-ориентирован, а Silero запускается на центральном процессоре, если не задан `vad.silero_device`. Чтобы уменьшить нагрузку на слабом железе:

* увеличьте `vad.silero_cadence_ms` или `vad.silero_min_activation_duration_ms`, чтобы реже вызывать модель и обрабатывать крупные батчи;
* поднимите `webrtc_escalation_low_threshold`, чтобы чаще считать сомнительные участки тишиной;
* при необходимости полностью отключите Silero, установив `audio.processing.vad.pipeline="webrtc"` или убрав пути к модели.

На мощных рабочих станциях можно перенести Silero на GPU (`vad.silero_device="cuda:0"`) или другой ускоритель, уменьшить cadence для более оперативных детектов и снизить верхний порог эскалации, чаще прибегая к нейросетевому анализу. Активация GPU увеличивает требования к памяти, поэтому для многочисленных одновременных потоков полезно настроить cadence и минимальную длительность так, чтобы сбалансировать задержку и использование видеопамяти.

### Автоматическая регулировка усиления (AGC)

Параметры AGC позволяют выровнять уровень входного сигнала до заданной громкости и также настраиваются через `cfg.audio.processing`:

* `audio.processing.agc.enabled` — включает/выключает AGC.
* `audio.processing.agc.target_level_dbfs` — целевой уровень в децибелах относительно полной шкалы (диапазон −100…0 дБFS). Чем ближе к нулю, тем громче результат.
* `audio.processing.agc.max_gain_db` — максимально допустимое усиление (0…60 дБ). Ограничивает, насколько сильно AGC может поднимать уровень.
* `audio.processing.agc.attack_ms` — время атаки в миллисекундах (1…1000). Чем меньше значение, тем быстрее система реагирует на увеличение громкости.
* `audio.processing.agc.release_ms` — время спада в миллисекундах (не меньше `audio.processing.agc.attack_ms`, максимум 5000). Управляет скоростью возврата к нормальному уровню после громких участков.
* `audio.processing.agc.headroom_db` — запас до клиппинга, который удерживает лимитер; значения 0…12 дБ позволяют избежать сатурации в пиках.
* `audio.processing.agc.limiter_attack_ms` — атака лимитера, контролирующая, насколько быстро он снижает усиление при перегрузке (0.1…100 мс).
* `audio.processing.agc.limiter_release_ms` — отпускание лимитера; должно быть не меньше атаки и обычно лежит в диапазоне 10…5000 мс.

Если значения выходят за допустимый диапазон, они автоматически корректируются при загрузке конфигурации. Итоговое усиление применяется ко всем кадрам, попадающим в обработчик, что позволяет поддерживать стабильный уровень сигнала для последующих модулей (распознавание речи, запись и т. п.).

## Буферизация речи для STT

`audio.writer.BufferedSpeechWriter` подписывается на события `cfg.events.audio.processed_frame` и `cfg.events.audio.voice_activity`, накапливая PCM-кадры до, во время и после VAD-события. Это позволяет отправлять в движок распознавания речи сегменты без обрезанных начал и концов. Поведение настраивается через секцию `audio.buffer` в `config/config.json` (и, соответственно, `cfg.audio.buffer`):

* `pre_roll_ms` — сколько миллисекунд PCM держать в кольцевом буфере до активации голоса;
* `post_roll_ms` задаёт время ожидания продолжения после того, как VAD отметил тишину. В `config/config.json` установлено 800 мс при `min_silence_duration_ms=400`. Если VAD снова обнаружит голос за это время, фраза продолжится. Увеличение значения даёт больше времени на раздумье и замедляет реакцию в конце фразы, включая «Кодекс, стоп». Действует ограничение `max_silence_ms`.
* `max_silence_ms` — максимально допустимая тишина между активными кадрами, по достижении которой сегмент завершается;
* `max_segment_duration_ms` — ограничение на длительность одного сегмента (миллисекунды);
* `max_segment_bytes` — максимальный размер сегмента в байтах (ограничивает накопленный PCM);
* `queue_maxsize` — число ожидающих сегментов (по умолчанию 8). При переполнении удаляется старейший. Неположительное значение возвращает лимит по умолчанию.

Создать экземпляр можно через `BufferedSpeechWriter.from_config()`, который автоматически читает значения из `cfg.audio.buffer`.

## `audio.emotion`

В `core.config` присутствует секция `audio.emotion`, но в текущем коде
основной runtime (`agents.audio_agent.AudioAgent`) не создаёт и не запускает
отдельный emotion-analyzer. То есть это пока конфигурационный задел, а не
активный этап пайплайна Listener.

## Связанные компоненты и тесты

* Пакет `audio` содержит модули `microphone`, `processing`, `stt`, `writer` и служебные файлы вроде `config/silero_vad_config.json`.
* Интеграционные и модульные проверки лежат в `tests/test_microphone.py`, `tests/test_audio_processing.py`, `tests/test_vad_pipeline.py`, `tests/test_vad_pipeline_local_vad.py`, `tests/test_windows_audio_processing.py`, `tests/test_audio_stt.py`, `tests/test_gigaam_engine.py`, `tests/test_silero_vad_helper.py`, `tests/test_record.py`.
* Конфигурация и схемы типов описаны в `core.config`.

Используйте данный документ как точку входа при настройке, расширении и отладке аудио-подсистемы.
