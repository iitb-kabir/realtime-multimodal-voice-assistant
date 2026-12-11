"""Single-user, loopback-only server for an SSH-forwarded browser."""
import asyncio
import base64
import io
import json
import os
import threading
from collections import deque

from aiohttp import web
from PIL import Image
from engine import Engine, ROOT
from visual_memory import VisualMemory, Fact, change_question, recall_question


async def stream(request):
    if request.headers.get("Origin") and request.headers["Origin"] != "http://" + request.host:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=2**20)
    await ws.prepare(request)
    frames, history = deque(maxlen=2), deque(maxlen=3)
    last_answer_view = None
    memory = VisualMemory()
    recordings, jobs, previews = {}, {}, {}
    frame_jobs = set()
    engine = request.app["engine"]
    outgoing = asyncio.Queue()
    loop = asyncio.get_running_loop()

    async def send():
        while True:
            event = await outgoing.get()
            await ws.send_json(event)

    async def run(turn, data, views, prior, stop, typed=""):
        nonlocal last_answer_view
        def emit(kind, **fields):
            loop.call_soon_threadsafe(outgoing.put_nowait, dict(type=kind, turn=turn, **fields))
        try:
            preview = previews.pop(turn, None)
            question = typed or (await preview[1] if preview else await asyncio.to_thread(engine.transcribe, data, stop))
            print(f"turn {turn} heard {question!r}", flush=True)
            if not question.strip(" .?!").lower() or question.strip(" .?!").lower() in {"you", "oh", "mhm", "uh", "um"}:
                return
            anchor = memory.current
            recall = (memory.previous or anchor) if recall_question(question) else None
            comparison = anchor if change_question(question) and not recall else None
            features = await asyncio.gather(*views)
            result = await asyncio.to_thread(engine.answer, question, features, prior, stop, emit, comparison, recall)
            if result and not stop.is_set():
                history.append(result)
                if comparison:
                    if result[1].startswith("Before: ") and ". Now: " in result[1]:
                        label = result[1].split(". Now: ", 1)[1].strip().rstrip(".!?")
                        memory.remember(Fact(comparison.prompt, label, comparison.kind))
                elif not recall:
                    previous = memory.current
                    memory.observe(*result)
                    if memory.current is not previous:
                        last_answer_view = views[-1]
                print(f"turn {turn} answered {result[1]!r}", flush=True)
        except Exception as exc:
            emit("error", text=str(exc))
        finally:
            jobs.pop(turn, None)
            emit("cancelled" if stop.is_set() else "done")

    sender = asyncio.create_task(send())
    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                break
            event = json.loads(msg.data)
            kind, turn = event.get("type"), int(event.get("turn", 0))
            if kind == "frame":
                with Image.open(io.BytesIO(base64.b64decode(event["data"]))) as im:
                    if max(im.size) > 1920:
                        raise ValueError("Frame exceeds camera size limit")
                    if (event.get("changed", True) or not frames) and len(frame_jobs) < 2:
                        feature = asyncio.create_task(asyncio.to_thread(engine.encode_frame, im.convert("RGB")))
                        frames.append(feature)
                        frame_jobs.add(feature)
                        feature.add_done_callback(frame_jobs.discard)
            elif kind == "audio":
                if turn not in recordings:
                    recordings.clear()
                buf = recordings.setdefault(turn, bytearray())
                if len(buf) < 16000 * 2 * 30:
                    buf.extend(base64.b64decode(event["data"]))
            elif kind == "preview" and turn in recordings and turn not in previews:
                flag = threading.Event()
                task = asyncio.create_task(asyncio.to_thread(engine.transcribe, bytes(recordings[turn]), flag))
                previews[turn] = flag, task
            elif kind == "resume":
                if turn in previews:
                    previews.pop(turn)[0].set()
            elif kind == "cancel":
                recordings.pop(turn, None)
                if turn in jobs:
                    jobs[turn][0].set()
                else:
                    outgoing.put_nowait(dict(type="cancelled", turn=turn))
            elif kind in ("end", "question"):
                data = recordings.pop(turn, b"")
                typed = str(event.get("text", "")).strip()[:240] if kind == "question" else ""
                if (not data and not typed) or not frames:
                    outgoing.put_nowait(dict(type="error", turn=turn, text="A camera frame and speech are required."))
                elif turn not in jobs:
                    stop = threading.Event()
                    views = [last_answer_view, frames[-1]] if last_answer_view is not None else list(frames)
                    jobs[turn] = stop, asyncio.create_task(run(turn, bytes(data), views, list(history), stop, typed))
    finally:
        active = list(jobs.values()) + list(previews.values())
        for flag, task in active:
            flag.set()
        if active:
            await asyncio.gather(*(task for _, task in active), return_exceptions=True)
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
    return ws


async def index(request):
    return web.FileResponse(ROOT / "static/index.html")


if __name__ == "__main__":
    app = web.Application()
    app["engine"] = Engine()
    app.router.add_get("/ws", stream)
    app.router.add_get("/", index)
    app.router.add_static("/static/", ROOT / "static")
    web.run_app(app, host="127.0.0.1", port=int(os.getenv("PORT", "8765")))

