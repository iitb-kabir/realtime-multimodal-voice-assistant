import asyncio
import base64
import io
import threading
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from server import stream


def frame(color):
    with io.BytesIO() as buffer:
        Image.new("RGB", (32, 24), color).save(buffer, "PNG")
        return base64.b64encode(buffer.getvalue()).decode()


class FrameSelectionTest(unittest.IsolatedAsyncioTestCase):
    async def test_typed_question_uses_frame_sent_while_encoders_are_busy(self):
        loop = asyncio.get_running_loop()
        both_encoding = asyncio.Event()
        release = threading.Event()

        class Engine:
            started = 0

            def encode_frame(self, image):
                self.started += 1
                if self.started == 2:
                    loop.call_soon_threadsafe(both_encoding.set)
                if not release.wait(5):
                    raise TimeoutError("Test encoder did not release")
                return image.getpixel((0, 0))

            def answer(self, question, images, history, stop, emit, anchor, recall, record_views):
                label = str(images[-1])
                emit("text", text=label)
                return question, label

        app = web.Application()
        app["engine"] = Engine()
        app.router.add_get("/ws", stream)
        async with TestClient(TestServer(app)) as client, client.ws_connect("/ws") as ws:
            try:
                for color in ("red", "blue"):
                    await ws.send_json(dict(type="frame", data=frame(color)))
                await asyncio.wait_for(both_encoding.wait(), 3)
                await ws.send_json(dict(type="frame", data=frame("lime")))
                await ws.send_json(dict(type="question", turn=1, text="What am I holding?"))
                # A cancellation acknowledgement confirms the server read the preceding frames.
                await ws.send_json(dict(type="cancel", turn=0))
                self.assertEqual((await ws.receive_json(timeout=3))["type"], "cancelled")
            finally:
                release.set()
            answer = await ws.receive_json(timeout=3)
            self.assertEqual(answer, dict(type="text", turn=1, text="(0, 255, 0)"))
