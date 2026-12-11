"""Repeatable end-to-end transport/inference check, independent of camera permissions."""
import argparse
import asyncio
import base64
import io
import json
import time
import wave
import numpy as np
from aiohttp import ClientSession
from PIL import Image, ImageDraw
from pathlib import Path


def audio_fixture(question):
    from engine import Flite
    with wave.open(io.BytesIO(Flite().speak(question))) as wav:
        original = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
        duration = len(original) / wav.getframerate()
        return np.interp(np.arange(round(duration * 16000)) / 16000,
                         np.arange(len(original)) / wav.getframerate(), original).astype("<i2").tobytes()


async def check(url, runs, pcm, realtime, interrupt_audio=False):
    image = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(image).rectangle((60, 20, 260, 220), fill="red")
    jpg = io.BytesIO()
    image.save(jpg, format="JPEG")
    samples = np.frombuffer(pcm, "<i2")
    voiced = np.flatnonzero(np.abs(samples.astype(np.int32)) > 300)
    pcm = samples[:voiced[-1]+1].tobytes()
    async with ClientSession() as client, client.ws_connect(url) as ws:
        await ws.send_json(dict(type="frame", data=base64.b64encode(jpg.getvalue()).decode()))
        for turn in range(1, runs+2):
            color = ("red", "blue", "green")[(turn-1) % 3]
            ImageDraw.Draw(image).rectangle((60, 20, 260, 220), fill=color)
            jpg = io.BytesIO()
            image.save(jpg, format="JPEG")
            await ws.send_json(dict(type="frame", changed=True, data=base64.b64encode(jpg.getvalue()).decode()))
            for i in range(0, len(pcm), 640):
                await ws.send_json(dict(type="audio", turn=turn, data=base64.b64encode(pcm[i:i+640]).decode()))
                if realtime:
                    await asyncio.sleep(.020)
            start = time.perf_counter()
            if realtime:
                silence = base64.b64encode(bytes(640)).decode()
                for block in range(1, 17):
                    await asyncio.sleep(.020)
                    await ws.send_json(dict(type="audio", turn=turn, data=silence))
                    if block == 6:
                        await ws.send_json(dict(type="preview", turn=turn))
            endpoint = time.perf_counter()
            await ws.send_json(dict(type="end", turn=turn))
            row = dict(turn=turn, expected=color, text="", audio_bytes=0)
            cancel_start = None
            while True:
                msg = await asyncio.wait_for(ws.receive_json(), 90)
                kind = msg["type"]
                if kind == "audio":
                    audio = base64.b64decode(msg["data"])
                    with wave.open(io.BytesIO(audio)) as wav:
                        assert wav.getnframes() > 0
                    row["audio_bytes"] += len(audio)
                    row.setdefault("endpoint_to_audio_ms", round(1000*(time.perf_counter()-endpoint)))
                    if realtime:
                        row.setdefault("last_speech_to_audio_ms", round(1000*(time.perf_counter()-start)))
                    if turn == runs+1 and interrupt_audio and cancel_start is None:
                        cancel_start = time.perf_counter()
                        await ws.send_json(dict(type="cancel", turn=turn))
                elif kind == "transcript":
                    row["heard"] = msg["text"]
                    if turn == runs+1 and not interrupt_audio:
                        cancel_start = time.perf_counter()
                        await ws.send_json(dict(type="cancel", turn=turn))
                elif kind == "text":
                    row["text"] += msg["text"]
                elif kind == "error":
                    raise RuntimeError(msg["text"])
                elif kind in ("done", "cancelled"):
                    row["status"] = kind
                    if cancel_start is not None:
                        row["cancel_ack_ms"] = round(1000*(time.perf_counter()-cancel_start))
                        assert kind == "cancelled"
                    else:
                        assert row["audio_bytes"] and row["heard"]
                    print(json.dumps(row), flush=True)
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--url", default="http://127.0.0.1:8765/ws")
    parser.add_argument("--fixture", type=Path, help="Read raw mono 16 kHz little-endian int16 question")
    parser.add_argument("--write-fixture", type=Path)
    parser.add_argument("--realtime", action="store_true", help="Replay at microphone speed with 320 ms of trailing silence")
    parser.add_argument("--question", default="What color is the square?")
    parser.add_argument("--interrupt-after-audio", action="store_true")
    args = parser.parse_args()
    pcm = args.fixture.read_bytes() if args.fixture else audio_fixture(args.question)
    if args.write_fixture:
        args.write_fixture.write_bytes(pcm)
    else:
        asyncio.run(check(args.url, args.runs, pcm, args.realtime, args.interrupt_after_audio))
