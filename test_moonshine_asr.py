import asyncio
import threading
import unittest
from types import SimpleNamespace

from moonshine_asr import MoonshineTurn


class TrackingStream:
    def __init__(self, loop):
        self.loop = loop
        self.fed = asyncio.Event()
        self.samples = []
        self.finalized = False
        self.closed = False

    def start(self):
        pass

    def add_audio(self, samples, rate):
        self.samples.extend(samples)
        self.loop.call_soon_threadsafe(self.fed.set)

    def stop(self):
        self.finalized = True
        return SimpleNamespace(lines=[SimpleNamespace(text="What changed?")])

    def close(self):
        self.closed = True


class MoonshineTurnTest(unittest.IsolatedAsyncioTestCase):
    def start_turn(self):
        stream = TrackingStream(asyncio.get_running_loop())
        transcriber = SimpleNamespace(create_stream=lambda: stream)
        return MoonshineTurn(transcriber, threading.Lock()), stream

    async def test_stream_receives_speech_before_endpoint_and_flushes_tail(self):
        turn, stream = self.start_turn()
        turn.feed(b"\x00\x40" * 1600)
        await asyncio.wait_for(stream.fed.wait(), 2)
        self.assertFalse(stream.finalized)
        self.assertEqual(stream.samples, [0.5] * 1600)
        turn.feed(b"\x00\xc0" * 320)
        self.assertEqual(await asyncio.wait_for(turn.finish(), 2), "What changed?")
        self.assertEqual(stream.samples[1600:], [-0.5] * 320)
        self.assertTrue(stream.finalized and stream.closed)

    async def test_cancelled_recording_closes_without_emitting_a_transcript(self):
        turn, stream = self.start_turn()
        turn.feed(bytes(3200))
        await asyncio.wait_for(stream.fed.wait(), 2)
        turn.cancel()
        self.assertEqual(await asyncio.wait_for(turn.task, 2), "")
        self.assertFalse(stream.finalized)
        self.assertTrue(stream.closed)
