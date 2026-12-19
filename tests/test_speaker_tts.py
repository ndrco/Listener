import asyncio
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audio.ducking as ducking_module
from audio.ducking import (
    PulseAudioDucker,
    SinkInputVolume,
    build_ducking_steps,
    parse_sink_input_volumes,
    restore_all_ducking,
)
from speaker.config import PiperConfig, PlaybackConfig
from speaker.tts import (
    PiperSpeechEngine,
    build_piper_args,
    build_playback_args,
    build_stream_restore_id,
    resolve_piper_command,
    create_speech_engine,
    split_complete_speech_units,
    split_speech_units,
)


class SpeechUnitTests(unittest.TestCase):
    def test_factory_keeps_piper_as_backward_compatible_default(self):
        from speaker.config import SpeakerConfig

        engine = create_speech_engine(SpeakerConfig())

        self.assertIsInstance(engine, PiperSpeechEngine)
        self.assertIsNotNone(engine.text_normalizer)

    def test_factory_builds_isolated_voxcpm_worker_with_piper_fallback(self):
        from speaker.config import SpeakerConfig
        from speaker.neural_tts import FallbackSpeechEngine, NeuralSpeechEngine

        config = SpeakerConfig().merge_dict(
            {
                "tts": {"backend": "voxcpm2"},
                "voxcpm2": {
                    "python": "/tmp/vox-python",
                    "model_path": "/tmp/vox-model",
                    "reference_wav_path": "/tmp/reference.wav",
                },
            }
        )

        engine = create_speech_engine(config)

        self.assertIsInstance(engine, FallbackSpeechEngine)
        self.assertIsInstance(engine.primary, NeuralSpeechEngine)
        command = engine.primary.client.command
        self.assertEqual(command[0], "/tmp/vox-python")
        self.assertIn("voxcpm2_worker.py", command[1])
        self.assertIn("/tmp/vox-model", command)
        self.assertIn("/tmp/reference.wav", command)
        self.assertIsNotNone(engine.primary.client.text_normalizer)
        self.assertIsNotNone(engine.fallback.text_normalizer)

    def test_factory_builds_isolated_cosyvoice_worker(self):
        from speaker.config import SpeakerConfig
        from speaker.neural_tts import FallbackSpeechEngine, NeuralSpeechEngine

        config = SpeakerConfig().merge_dict(
            {
                "tts": {"backend": "cosyvoice3"},
                "cosyvoice3": {
                    "python": "/tmp/cosy-python",
                    "repo_path": "/tmp/cosy-repo",
                    "model_path": "/tmp/cosy-model",
                    "prompt_wav_path": "/tmp/prompt.wav",
                    "wetext_path": "/tmp/wetext",
                },
            }
        )

        engine = create_speech_engine(config)

        self.assertIsInstance(engine, FallbackSpeechEngine)
        self.assertIsInstance(engine.primary, NeuralSpeechEngine)
        command = engine.primary.client.command
        self.assertEqual(command[0], "/tmp/cosy-python")
        self.assertIn("cosyvoice3_worker.py", command[1])
        self.assertIn("/tmp/cosy-repo", command)
        self.assertIn("/tmp/cosy-model", command)
        self.assertIn("/tmp/prompt.wav", command)
        self.assertIn("/tmp/wetext", command)
        self.assertNotIn("--normalize-numbers", command)
        self.assertIsNotNone(engine.primary.client.text_normalizer)
        self.assertIsNotNone(engine.fallback.text_normalizer)

    def test_factory_uses_listener_python_for_neural_workers_by_default(self):
        from speaker.config import SpeakerConfig
        from speaker.neural_tts import FallbackSpeechEngine

        for backend in ("voxcpm2", "cosyvoice3"):
            config = SpeakerConfig().merge_dict({"tts": {"backend": backend}})

            engine = create_speech_engine(config)

            self.assertIsInstance(engine, FallbackSpeechEngine)
            self.assertEqual(engine.primary.client.command[0], sys.executable)

    def setUp(self):
        self._ducking_state_dir = TemporaryDirectory()
        self._old_ducking_state_path = ducking_module._DUCKING_STATE_PATH
        ducking_module._DUCKING_STATE_PATH = (
            Path(self._ducking_state_dir.name) / "ducking_state.json"
        )

    def tearDown(self):
        ducking_module._DUCKING_STATE_PATH = self._old_ducking_state_path
        self._ducking_state_dir.cleanup()

    def test_split_speech_units_keeps_trailing_emoji_separate(self):
        text = "Сисадмин в раю просит доступ root. Ему говорят: «Зачем?» Он: «Просто посмотреть». 😼"

        self.assertEqual(
            split_speech_units(text),
            [
                "Сисадмин в раю просит доступ root.",
                "Ему говорят: «Зачем?»",
                "Он: «Просто посмотреть».",
                "😼",
            ],
        )

    def test_split_speech_units_collapses_whitespace(self):
        self.assertEqual(split_speech_units("  One.\n\nTwo  "), ["One.", "Two"])

    def test_split_complete_speech_units_excludes_incomplete_tail(self):
        self.assertEqual(split_complete_speech_units("One. Two"), ["One."])

    def test_split_speech_units_keeps_ellipsis_with_sentence(self):
        text = "Ангелы говорят: «Не трогай ничего важного...» 😼"

        self.assertEqual(
            split_speech_units(text),
            ["Ангелы говорят: «Не трогай ничего важного...»", "😼"],
        )

    def test_split_speech_units_skips_punctuation_only(self):
        self.assertEqual(split_speech_units(". .» 😼"), ["😼"])

    def test_piper_normalizes_text_before_synthesis(self):
        async def _runner():
            engine = PiperSpeechEngine(
                PiperConfig(),
                PlaybackConfig(),
                manage_ducking=False,
                text_normalizer=lambda text: text.replace("2", "два"),
            )
            synthesized: list[str] = []

            async def fake_synthesize(text, _output):
                synthesized.append(text)

            async def fake_play(_output):
                return None

            engine._synthesize = fake_synthesize  # type: ignore[method-assign]
            engine._play = fake_play  # type: ignore[method-assign]

            await engine.speak("2 чашки.")

            self.assertEqual(synthesized, ["два чашки."])

        asyncio.run(_runner())

    def test_resolve_piper_command_prefers_venv_python_for_entrypoint(self):
        with TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / ".venv" / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "python3").touch()
            (bin_dir / "piper").touch()

            self.assertEqual(
                resolve_piper_command(str(bin_dir / "piper")),
                [str(bin_dir / "python3"), "-m", "piper"],
            )

    def test_resolve_piper_command_uses_python_module_mode(self):
        self.assertEqual(
            resolve_piper_command("/tmp/venv/bin/python3"),
            ["/tmp/venv/bin/python3", "-m", "piper"],
        )

    def test_build_piper_args_includes_volume(self):
        config = PiperConfig(
            command="/tmp/venv/bin/python3",
            model="/tmp/model.onnx",
            volume=0.7,
            sentence_silence=0.4,
            extra_args=["--noise-scale", "0.5"],
        )

        self.assertEqual(
            build_piper_args(config, Path("/tmp/out.wav")),
            [
                "/tmp/venv/bin/python3",
                "-m",
                "piper",
                "--model",
                "/tmp/model.onnx",
                "--output-file",
                "/tmp/out.wav",
                "--sentence-silence",
                "0.4",
                "--volume",
                "0.7",
                "--noise-scale",
                "0.5",
            ],
        )

    def test_build_playback_args_sets_speaker_properties(self):
        class PlaybackConfigStub:
            command = "/usr/bin/paplay"
            client_name = "Speaker"
            stream_name = "Speaker TTS"

        self.assertEqual(
            build_playback_args(PlaybackConfigStub(), Path("/tmp/out.wav")),
            [
                "/usr/bin/paplay",
                "--client-name",
                "Speaker",
                "--stream-name",
                "Speaker TTS",
                "--volume=65536",
                "--property=application.id=speaker",
                "--property=state.restore-props=false",
                "--property=state.restore-target=false",
                "--property=module-stream-restore.id="
                f"{build_stream_restore_id(Path('/tmp/out.wav'))}",
                "/tmp/out.wav",
            ],
        )

    def test_auto_playback_prefers_paplay_on_linux_when_available(self):
        class PlaybackConfigStub:
            backend = "auto"
            command = "/bin/true"
            timeout_s = 120

        async def _runner():
            engine = PiperSpeechEngine(PiperConfig(), PlaybackConfigStub())  # type: ignore[arg-type]
            calls: list[str] = []

            async def fake_subprocess(output):
                calls.append(f"subprocess:{output.name}")

            async def fake_sounddevice(output):
                calls.append(f"sounddevice:{output.name}")

            engine._play_subprocess = fake_subprocess  # type: ignore[method-assign]
            engine._play_sounddevice = fake_sounddevice  # type: ignore[method-assign]

            await engine._play(Path("/tmp/out.wav"))

            self.assertEqual(calls, ["subprocess:out.wav"])

        asyncio.run(_runner())

    def test_parse_sink_input_volumes_extracts_channel_values(self):
        payload = [
            {
                "index": 12,
                "volume": {
                    "front-left": {"value": 65536},
                    "front-right": {"value": 60000},
                },
            },
            {"index": 13, "volume": {}},
            {"index": "bad", "volume": {"front-left": {"value": 1}}},
        ]

        snapshot = parse_sink_input_volumes(payload)

        self.assertEqual(len(snapshot), 1)
        self.assertEqual(snapshot[0].sink_input_id, 12)
        self.assertEqual(snapshot[0].volumes, [65536, 60000])

    def test_parse_sink_input_volumes_skips_speaker_streams(self):
        payload = [
            {
                "index": 20,
                "volume": {"mono": {"value": 16384}},
                "properties": {
                    "application.id": "speaker",
                    "application.name": "Speaker",
                    "media.name": "Speaker TTS",
                },
            },
            {
                "index": 21,
                "volume": {"mono": {"value": 65536}},
                "properties": {
                    "application.name": "Speaker",
                    "media.name": "Speaker TTS",
                },
            },
            {
                "index": 22,
                "volume": {"mono": {"value": 65536}},
                "properties": {"application.name": "Music"},
            },
        ]

        snapshot = parse_sink_input_volumes(payload)

        self.assertEqual(
            snapshot,
            [
                SinkInputVolume(
                    sink_input_id=22,
                    volumes=[65536],
                    channel_names=["mono"],
                    application_name="Music",
                )
            ],
        )

    def test_build_ducking_steps_ramps_down_to_target_scale(self):
        snapshot = [SinkInputVolume(sink_input_id=7, volumes=[100, 80])]

        steps = build_ducking_steps(snapshot, 0.5, 20, step_ms=20)

        self.assertEqual(
            steps,
            [
                [SinkInputVolume(sink_input_id=7, volumes=[75, 60])],
                [SinkInputVolume(sink_input_id=7, volumes=[50, 40])],
            ],
        )

    def test_build_ducking_steps_restore_returns_to_original_volume(self):
        snapshot = [SinkInputVolume(sink_input_id=7, volumes=[100, 80])]

        steps = build_ducking_steps(snapshot, 0.5, 60, restore=True, step_ms=20)

        self.assertEqual(steps[0], [SinkInputVolume(sink_input_id=7, volumes=[62, 50])])
        self.assertEqual(steps[-1], [SinkInputVolume(sink_input_id=7, volumes=[100, 80])])

    def test_build_ducking_steps_without_duration_jumps_to_final_state(self):
        snapshot = [SinkInputVolume(sink_input_id=9, volumes=[120])]

        self.assertEqual(
            build_ducking_steps(snapshot, 0.25, 0),
            [[SinkInputVolume(sink_input_id=9, volumes=[30])]],
        )

    def test_parse_sink_input_volumes_excludes_listener_sounddevice_stream(self):
        for name in ("python", "python3.12", "python3.14"):
            with self.subTest(name=name):
                properties = {"application.name": f"PipeWire ALSA [{name}]",
                              "media.name": "ALSA Playback"}
                payload = [
                    {"index": i, "volume": {"mono": {"value": 22938}},
                     "properties": dict(properties, **{"application.process.id": pid})}
                    for i, pid in enumerate((str(os.getpid()), os.getpid() + 1, None), 1)
                ]
                snapshot = parse_sink_input_volumes(payload, exclude_speaker=True)
                self.assertEqual([item.sink_input_id for item in snapshot], [2, 3])
                self.assertEqual(snapshot[0].volumes, [22938])

    def test_nested_ducking_restores_original_volume(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0

            def __init__(self, volume_scale):
                self.volume_scale = volume_scale

        async def _runner():
            state = {"volumes": [100]}

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return [SinkInputVolume(sink_input_id=7, volumes=list(state["volumes"]))]

            async def fake_run_pactl(*args):
                self.assertEqual(args[0], "set-sink-input-volume")
                self.assertEqual(args[1], "7")
                state["volumes"] = [int(value) for value in args[2:]]

            async def fake_normalize_listener_output():
                return []

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(
                    ducking_module,
                    "normalize_active_listener_output_streams",
                    fake_normalize_listener_output,
                ),
            ):
                first = PulseAudioDucker(DuckerConfig(0.6), exclude_speaker=False)
                second = PulseAudioDucker(DuckerConfig(0.35), exclude_speaker=False)

                await first.duck()
                self.assertEqual(state["volumes"], [60])
                await second.duck()
                self.assertEqual(state["volumes"], [35])
                await first.restore()
                self.assertEqual(state["volumes"], [35])
                await second.restore()
                self.assertEqual(state["volumes"], [100])

            self.assertEqual(ducking_module._DUCKING_ACTIVE_SCALES, {})
            self.assertEqual(ducking_module._DUCKING_ORIGINALS, {})

        asyncio.run(_runner())

    def test_ducking_restores_wireplumber_route_settings_when_stream_disappears(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0
            volume_scale = 0.35

        async def _runner():
            original = SinkInputVolume(
                sink_input_id=42,
                volumes=[65536, 65536],
                channel_names=["front-left", "front-right"],
                application_name="Google Chrome",
            )
            state = {"current": [original]}
            metadata_calls: list[tuple[str, ...]] = []

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return list(state["current"])

            async def fake_run_pactl(*args):
                state["current"] = [
                    SinkInputVolume(
                        sink_input_id=42,
                        volumes=[int(value) for value in args[2:]],
                        channel_names=["front-left", "front-right"],
                        application_name="Google Chrome",
                    )
                ]

            async def fake_run_pw_metadata(*args):
                metadata_calls.append(tuple(args))

            async def fake_normalize_listener_output():
                return []

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(ducking_module, "_run_pw_metadata", fake_run_pw_metadata),
                patch.object(
                    ducking_module,
                    "normalize_active_listener_output_streams",
                    fake_normalize_listener_output,
                ),
            ):
                ducker = PulseAudioDucker(DuckerConfig(), exclude_speaker=False)

                await ducker.duck()
                self.assertEqual(state["current"][0].volumes, [22938, 22938])
                state["current"] = []
                await ducker.restore()

            self.assertTrue(metadata_calls)
            self.assertEqual(
                metadata_calls[-1][1],
                "restore.stream.Output/Audio.application.name:Google Chrome",
            )
            self.assertIn('"volumes":[1.0,1.0]', metadata_calls[-1][2])
            self.assertIn('"channels":["FL","FR"]', metadata_calls[-1][2])

        asyncio.run(_runner())

    def test_restore_all_ducking_forces_original_volume_recovery(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0
            volume_scale = 0.35

        async def _runner():
            state = {"volumes": [100]}

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return [SinkInputVolume(sink_input_id=7, volumes=list(state["volumes"]))]

            async def fake_run_pactl(*args):
                self.assertEqual(args[0], "set-sink-input-volume")
                self.assertEqual(args[1], "7")
                state["volumes"] = [int(value) for value in args[2:]]

            async def fake_normalize_listener_output_state():
                return {"route_keys": [], "stream_ids": []}

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(
                    ducking_module,
                    "normalize_listener_output_volume_state",
                    fake_normalize_listener_output_state,
                ),
            ):
                ducker = PulseAudioDucker(DuckerConfig(), exclude_speaker=False)

                await ducker.duck()
                self.assertEqual(state["volumes"], [35])
                result = await restore_all_ducking()

            self.assertEqual(state["volumes"], [100])
            self.assertTrue(result["restored"])
            self.assertEqual(result["restored_sink_input_ids"], [7])
            self.assertEqual(ducking_module._DUCKING_ACTIVE_SCALES, {})
            self.assertEqual(ducking_module._DUCKING_ORIGINALS, {})

        asyncio.run(_runner())

    def test_restore_all_ducking_recovers_persisted_baseline_after_memory_loss(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0
            volume_scale = 0.5

        async def _runner():
            state = {"volumes": [100, 100]}
            metadata_calls: list[tuple[str, ...]] = []

            def current_item():
                return SinkInputVolume(
                    sink_input_id=7,
                    volumes=list(state["volumes"]),
                    channel_names=["front-left", "front-right"],
                    application_name="Google Chrome",
                    media_name="Playback",
                )

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return [current_item()]

            async def fake_run_pactl(*args):
                self.assertEqual(args[0], "set-sink-input-volume")
                self.assertEqual(args[1], "7")
                state["volumes"] = [int(value) for value in args[2:]]

            async def fake_run_pw_metadata(*args):
                metadata_calls.append(tuple(args))

            async def fake_normalize_listener_output_state():
                return {"route_keys": [], "stream_ids": []}

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(ducking_module, "_run_pw_metadata", fake_run_pw_metadata),
                patch.object(
                    ducking_module,
                    "normalize_listener_output_volume_state",
                    fake_normalize_listener_output_state,
                ),
            ):
                ducker = PulseAudioDucker(DuckerConfig(), exclude_speaker=False)
                await ducker.duck()
                self.assertEqual(state["volumes"], [50, 50])

                ducking_module._ACTIVE_DUCKERS.clear()
                ducking_module._DUCKING_ACTIVE_SCALES.clear()
                ducking_module._DUCKING_ORIGINALS.clear()

                result = await restore_all_ducking()

            self.assertEqual(state["volumes"], [100, 100])
            self.assertTrue(result["restored"])
            self.assertEqual(result["persisted_baselines"], 1)
            self.assertEqual(result["restored_sink_input_ids"], [7])
            self.assertFalse(ducking_module._DUCKING_STATE_PATH.exists())
            self.assertTrue(metadata_calls)

        asyncio.run(_runner())

    def test_ducker_restore_recovers_recreated_stream_by_route_key(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0
            volume_scale = 0.6

        async def _runner():
            metadata_calls: list[tuple[str, ...]] = []
            state = {
                "current": [
                    SinkInputVolume(
                        sink_input_id=7,
                        volumes=[100, 100],
                        channel_names=["front-left", "front-right"],
                        application_name="Google Chrome",
                        media_name="Playback",
                    )
                ]
            }

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return [
                    SinkInputVolume(
                        sink_input_id=item.sink_input_id,
                        volumes=list(item.volumes),
                        channel_names=list(item.channel_names),
                        application_name=item.application_name,
                        media_name=item.media_name,
                    )
                    for item in state["current"]
                ]

            async def fake_run_pactl(*args):
                self.assertEqual(args[0], "set-sink-input-volume")
                sink_input_id = int(args[1])
                for index, item in enumerate(state["current"]):
                    if item.sink_input_id == sink_input_id:
                        state["current"][index] = SinkInputVolume(
                            sink_input_id=item.sink_input_id,
                            volumes=[int(value) for value in args[2:]],
                            channel_names=item.channel_names,
                            application_name=item.application_name,
                            media_name=item.media_name,
                        )
                        return
                raise ducking_module.DuckingError(f"missing sink input {sink_input_id}")

            async def fake_run_pw_metadata(*args):
                metadata_calls.append(tuple(args))

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(ducking_module, "_run_pw_metadata", fake_run_pw_metadata),
            ):
                ducker = PulseAudioDucker(DuckerConfig(), exclude_speaker=False)

                await ducker.duck()
                self.assertEqual(state["current"][0].volumes, [60, 60])
                state["current"] = [
                    SinkInputVolume(
                        sink_input_id=19,
                        volumes=[60, 60],
                        channel_names=["front-left", "front-right"],
                        application_name="Google Chrome",
                        media_name="Playback",
                    )
                ]

                await ducker.restore()

            self.assertEqual(state["current"][0].volumes, [100, 100])
            self.assertFalse(ducking_module._DUCKING_STATE_PATH.exists())
            self.assertTrue(metadata_calls)

        asyncio.run(_runner())

    def test_ducker_restore_keeps_persisted_baseline_until_forced_recovery(self):
        class DuckerConfig:
            enabled = True
            fade_in_ms = 0
            fade_out_ms = 0
            volume_scale = 0.6

        async def _runner():
            metadata_calls: list[tuple[str, ...]] = []
            state = {
                "current": [
                    SinkInputVolume(
                        sink_input_id=7,
                        volumes=[100, 100],
                        channel_names=["front-left", "front-right"],
                        application_name="Google Chrome",
                        media_name="Playback",
                    )
                ]
            }

            async def fake_list_sink_inputs(*, exclude_speaker=True):
                return [
                    SinkInputVolume(
                        sink_input_id=item.sink_input_id,
                        volumes=list(item.volumes),
                        channel_names=list(item.channel_names),
                        application_name=item.application_name,
                        media_name=item.media_name,
                    )
                    for item in state["current"]
                ]

            async def fake_run_pactl(*args):
                self.assertEqual(args[0], "set-sink-input-volume")
                sink_input_id = int(args[1])
                for index, item in enumerate(state["current"]):
                    if item.sink_input_id == sink_input_id:
                        state["current"][index] = SinkInputVolume(
                            sink_input_id=item.sink_input_id,
                            volumes=[int(value) for value in args[2:]],
                            channel_names=item.channel_names,
                            application_name=item.application_name,
                            media_name=item.media_name,
                        )
                        return
                raise ducking_module.DuckingError(f"missing sink input {sink_input_id}")

            async def fake_run_pw_metadata(*args):
                metadata_calls.append(tuple(args))

            async def fake_normalize_listener_output_state():
                return {"route_keys": [], "stream_ids": []}

            ducking_module._ACTIVE_DUCKERS.clear()
            ducking_module._DUCKING_ACTIVE_SCALES.clear()
            ducking_module._DUCKING_ORIGINALS.clear()
            with (
                patch.object(ducking_module, "_list_sink_inputs", fake_list_sink_inputs),
                patch.object(ducking_module, "_run_pactl", fake_run_pactl),
                patch.object(ducking_module, "_run_pw_metadata", fake_run_pw_metadata),
                patch.object(
                    ducking_module,
                    "normalize_listener_output_volume_state",
                    fake_normalize_listener_output_state,
                ),
            ):
                ducker = PulseAudioDucker(DuckerConfig(), exclude_speaker=False)

                await ducker.duck()
                self.assertEqual(state["current"][0].volumes, [60, 60])

                state["current"] = []
                await ducker.restore()
                self.assertTrue(ducking_module._DUCKING_STATE_PATH.exists())

                state["current"] = [
                    SinkInputVolume(
                        sink_input_id=23,
                        volumes=[60, 60],
                        channel_names=["front-left", "front-right"],
                        application_name="Google Chrome",
                        media_name="Playback",
                    )
                ]
                result = await restore_all_ducking()

            self.assertEqual(state["current"][0].volumes, [100, 100])
            self.assertTrue(result["restored"])
            self.assertEqual(result["restored_sink_input_ids"], [23])
            self.assertFalse(ducking_module._DUCKING_STATE_PATH.exists())
            self.assertTrue(metadata_calls)

        asyncio.run(_runner())

    def test_normalize_active_listener_output_streams_sync_sets_listener_stream_to_full_volume(self):
        payload = [
            {
                "index": index,
                "volume": {"mono": {"value": 22938}},
                "properties": {
                    "application.name": f"PipeWire ALSA [{Path(sys.executable).name}]",
                    "media.name": "ALSA Playback",
                    "application.process.id": str(pid),
                },
            }
            for index, pid in [(47076, os.getpid()), (47077, os.getpid() + 1)]
        ]
        pactl_calls: list[tuple[str, ...]] = []
        metadata_calls: list[tuple[str, ...]] = []

        with (
            patch.object(ducking_module, "_list_raw_sink_inputs_sync", lambda: payload),
            patch.object(ducking_module, "_run_pactl_sync", lambda *args: pactl_calls.append(tuple(args))),
            patch.object(
                ducking_module,
                "_run_pw_metadata_sync",
                lambda *args: metadata_calls.append(tuple(args)),
            ),
        ):
            restored = ducking_module.normalize_active_listener_output_streams_sync(
                retries=1,
                delay_s=0.0,
            )

        self.assertEqual(restored, [47076])
        self.assertEqual(
            pactl_calls,
            [("set-sink-input-volume", "47076", "65536")],
        )
        self.assertTrue(metadata_calls)
        self.assertTrue(all(call[1].endswith("application.id:speaker") for call in metadata_calls))


if __name__ == "__main__":
    unittest.main()
