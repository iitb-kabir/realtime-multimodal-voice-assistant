"""Per-turn streaming recognition for the optional Moonshine backend."""
import asyncio
import threading

import numpy as np


class MoonshineASR:
    def __init__(self, checkpoint):
        try:
            from moonshine_voice import ModelArch, Transcriber
        except ImportError as exc:
            raise RuntimeError("Install moonshine-voice==0.1.6 to use ASR_BACKEND=moonshine") from exc

        if not checkpoint.is_dir():
            raise RuntimeError(f"Moonshine checkpoint not found at {checkpoint}. See the README download steps.")
        self.transcriber = Transcriber(checkpoint, ModelArch.SMALL_STREAMING, update_interval=0.2)
        self.lock = threading.Lock()
        print(f"Moonshine checkpoint {checkpoint} (English Small Streaming, CPU)", flush=True)

    def start_turn(self):
        return MoonshineTurn(self.transcriber, self.lock)


class MoonshineTurn:
    def __init__(self, transcriber, lock):
        self.pending = bytearray()
        self.ready = asyncio.Event()
        self.finished = False
        self.cancelled = False
        self.lock = lock
        self.task = asyncio.create_task(self._run(transcriber))

    def feed(self, data):
        self.pending.extend(data)
        if len(self.pending) >= 3200:  # 100 ms of 16 kHz int16 PCM.
            self.ready.set()

    def finish(self):
        self.finished = True
        self.ready.set()
        return self.task

    def cancel(self):
        self.cancelled = True
        self.pending.clear()
        self.ready.set()

    async def _call(self, operation, *args):
        # Serialize native operations on the shared transcriber, outside the event loop.
        def call():
            with self.lock:
                return operation(*args)

        return await asyncio.to_thread(call)

    async def _run(self, transcriber):
        if self.cancelled:
            return ""
        stream = await self._call(transcriber.create_stream)
        try:
            if self.cancelled:
                return ""
            await self._call(stream.start)
            while not self.cancelled:
                await self.ready.wait()
                self.ready.clear()
                if self.cancelled:
                    break
                if self.pending:
                    samples = np.frombuffer(bytes(self.pending), dtype="<i2").astype("float32") / 32768
                    self.pending.clear()
                    await self._call(stream.add_audio, samples, 16000)
                if self.finished and not self.pending and not self.cancelled:
                    transcript = await self._call(stream.stop)
                    if self.cancelled:
                        return ""
                    if transcript is None:
                        raise RuntimeError("Moonshine failed to finalize the transcript")
                    return " ".join(line.text.strip() for line in transcript.lines if line.text.strip())
            return ""
        finally:
            await self._call(stream.close)
