"""Check speech recognition and pauses locally, without assistant calls or playback."""

import argparse
import asyncio
from collections import deque
from contextlib import AsyncExitStack
import math
import os
from statistics import median


async def run(post_roll_ms: int | None) -> None:
    from agents.audio_agent import AudioAgent
    from agents.speech_gate_agent import SpeechGateAgent
    from core.bus import EventBus
    from core.config import cfg, load
    from core.runtime_state import RuntimeStateStore

    load()
    cfg.assistant.provider = "local"
    cfg.openclaw.enabled = cfg.indicators.enabled = False
    cfg.service.strict_startup = True
    if post_roll_ms is not None:
        cfg.audio.buffer.post_roll_ms = post_roll_ms
    if not cfg.audio.stt.enabled:
        raise SystemExit("Распознавание отключено в конфигурации.")

    bus = EventBus()
    audio = AudioAgent(bus=bus)
    gate = SpeechGateAgent(bus=bus, state_store=RuntimeStateStore(None))
    stop = asyncio.Event()
    silence = deque(maxlen=64)
    delays = []
    finals = accepted = 0

    async def activity(event):
        if not event.payload["active"]:
            silence.append(event.payload["timestamp"])

    async def final(event):
        nonlocal finals
        finals += 1
        p = event.payload
        # A newer phrase can already be in progress when STT finishes.
        end = next((t for t in reversed(silence)
                    if p["start_timestamp"] <= t <= p["end_timestamp"]), None)
        timing = ""
        if end is not None and end <= p["timestamp"]:
            delay = (p["timestamp"] - end) * 1000
            delays.append(delay)
            timing = f" | после VAD {delay:.0f} мс"
        print(f'{p["phrase_id"]} | {p["text"]} | STT {p["stt_ms"]:.0f} мс{timing}', flush=True)

    async def accept(event):
        nonlocal accepted
        accepted += 1
        p = event.payload
        print(f'{p["phrase_id"]} | ПРИНЯТО SpeechGate ({p["speech_gate_reason"]})', flush=True)

    async def terminate(event):
        print("Захват остановлен.", event.payload.get("reason", ""))
        stop.set()

    bus.subscribe(cfg.events.audio.voice_activity, activity)
    bus.subscribe(cfg.events.audio.stt_final, final)
    bus.subscribe(cfg.events.llm.accepted_phrase, accept)
    bus.subscribe(cfg.events.app.stop, terminate)
    async with AsyncExitStack() as stack:
        bus.start()
        stack.push_async_callback(bus.stop)
        stack.push_async_callback(gate.close)
        await gate.start()
        stack.push_async_callback(audio.close)
        await audio.start()
        print(f'Говори. Только локально | {audio.stt_status()["device"]} | '
              f'post_roll_ms={cfg.audio.buffer.post_roll_ms:g} | до 5 минут | Ctrl+C для выхода', flush=True)
        try:
            await asyncio.wait_for(stop.wait(), 300)
        except TimeoutError:
            pass
        finally:
            status = audio.stt_status()
            print(f'\nИтого | текстов {finals} | прошло фильтр {accepted} | '
                  f'потерь очереди {status.get("dropped_segments", "н/д")}')
            if delays:
                p95 = sorted(delays)[math.ceil(len(delays) * .95) - 1]
                print(f'После VAD | замеров {len(delays)} | медиана {median(delays):.0f} мс | '
                      f'p95 {p95:.0f} мс')
            if status.get("error"):
                print(status["error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mic", required=True, action="store_true", help="Открыть микрофон")
    parser.add_argument("--post-roll-ms", type=int, choices=[50, 300, 800],
                        help="Для сравнения. Если пропустить, используется настройка Listener.")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        asyncio.run(run(args.post_roll_ms))
    except KeyboardInterrupt:
        pass
