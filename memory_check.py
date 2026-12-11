"""Exercise two spoken turns across enough scene updates to evict a rolling frame."""
import asyncio
import base64
import io
from aiohttp import ClientSession
from PIL import Image, ImageDraw
from smoke import audio_fixture


async def frame(ws, color, offset):
    image = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(image).rectangle((45+offset, 20, 245+offset, 220), fill=color)
    jpg = io.BytesIO()
    image.save(jpg, format="JPEG")
    await ws.send_json(dict(type="frame", changed=True, data=base64.b64encode(jpg.getvalue()).decode()))
    await asyncio.sleep(.35)


async def ask(ws, turn, question, typed=False):
    if typed:
        await ws.send_json(dict(type="question", turn=turn, text=question))
    else:
        audio = audio_fixture(question)
        await ws.send_json(dict(type="audio", turn=turn, data=base64.b64encode(audio).decode()))
        await ws.send_json(dict(type="end", turn=turn))
    answer = ""

    while True:
        event = await asyncio.wait_for(ws.receive_json(), 60)
        if event["type"] == "error":
            raise RuntimeError(event["text"])
        if event["type"] == "text":
            answer += event["text"]
        if event["type"] == "done":
            print(f"{question} -> {answer}", flush=True)
            return answer.lower()


async def main():
    async with ClientSession() as client, client.ws_connect("http://127.0.0.1:8765/ws") as ws:
        await frame(ws, "red", 0)
        assert "red" in await ask(ws, 1, "What color is the square?")
        await ask(ws, 2, "How are you today?")
        for offset in (0, 10, 20):
            await frame(ws, "blue", offset)
        answer = await ask(ws, 3, "What changed?")
        assert "red" in answer and "blue" in answer and answer.index("red") < answer.index("blue")
        assert "red" in await ask(ws, 4, "What was the previous item?")
        await frame(ws, "green", 5)
        typed = await ask(ws, 5, "What changed?", typed=True)
        assert "blue" in typed and "green" in typed


if __name__ == "__main__":
    asyncio.run(main())
