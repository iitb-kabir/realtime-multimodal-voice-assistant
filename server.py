"""Single-user, loopback-only server for an SSH-forwarded browser."""
import asyncio
import base64
import io
import json
import os
import threading
from collections import deque
from dataclasses import dataclass

from aiohttp import web
from PIL import Image
from engine import Engine, ROOT
from diagnostics import Diagnostics
from visual_memory import VisualMemory, Fact, change_question, recall_question


@dataclass
class View:
    number: int
    received_at: float
    jpeg: bytes | None
    feature: asyncio.Task | None = None


async def stream(request):
    if request.headers.get("Origin") and request.headers["Origin"] != "http://" + request.host:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=2**20)
    await ws.prepare(request)
    frames, history = deque(maxlen=2), deque(maxlen=3)
    last_answer_view = None
    memory = VisualMemory()
    recordings, jobs = {}, {}
    frame_jobs = set()
    encoder_slots = asyncio.Semaphore(2)
    closing = False
    engine = request.app["engine"]
    outgoing = asyncio.Queue()
    loop = asyncio.get_running_loop()
    directory = os.getenv("DIAGNOSTICS_DIR")
    diagnostic = Diagnostics(directory) if directory and request.query.get("diagnostics") == "1" else None
    frame_number = 0

    def encode_jpeg(jpeg):
        with Image.open(io.BytesIO(jpeg)) as image:
            if max(image.size) > 1920:
                raise ValueError("Frame exceeds camera size limit")
            return engine.encode_frame(image.convert("RGB"))

    async def encode(view):
        try:
            async with encoder_slots:
                return await asyncio.to_thread(encode_jpeg, view.jpeg)
        finally:
            if not diagnostic:
                view.jpeg = None

    def frame_finished(task):
        frame_jobs.discard(task)
        if not task.cancelled():
            task.exception()  # A background frame may be superseded before a turn awaits it.
        if not closing and len(frame_jobs) < 2 and frames:
            prepare_frame(frames[-1])

    def prepare_frame(view):
        if view.feature is None:
            view.feature = asyncio.create_task(encode(view))
            frame_jobs.add(view.feature)
            view.feature.add_done_callback(frame_finished)
        return view.feature

    async def send():
        while True:
            event = await outgoing.get()
            await ws.send_json(event)
            if diagnostic and event["type"] in {"text", "done", "cancelled", "error"}:
                diagnostic.log(event["turn"], event["type"], text=event.get("text"))

    async def run(turn, data, views, prior, stop, typed, received_at, requested_frame):
        nonlocal last_answer_view
        def emit(kind, **fields):
            loop.call_soon_threadsafe(outgoing.put_nowait, dict(type=kind, turn=turn, **fields))
        folder = diagnostic.start(turn, "typed" if typed else "spoken", requested_frame) if diagnostic else None

        def save_views(count):
            selected = []
            for index, view in enumerate(views[-count:], 1):
                name = f"vision-{index}.jpg"
                (folder / name).write_bytes(view.jpeg)
                selected.append(dict(file=name, frame=view.number,
                                     age_at_commit_ms=round((received_at - view.received_at) * 1000)))
            diagnostic.log(turn, "vision_input", frames=selected)

        try:
            if folder and not typed:
                await asyncio.to_thread(Diagnostics.save_audio, folder, data)
            question = typed or await asyncio.to_thread(engine.transcribe, data, stop)
            if folder:
                diagnostic.log(turn, "input_text", text=question)
            if stop.is_set():
                return
            print(f"turn {turn} heard {question!r}", flush=True)
            if not question.strip(" .?!").lower() or question.strip(" .?!").lower() in {"you", "oh", "mhm", "uh", "um"}:
                return
            anchor = memory.current
            recall = (memory.previous or anchor) if recall_question(question) else None
            comparison = anchor if change_question(question) and not recall else None
            features = await asyncio.gather(*(prepare_frame(view) for view in views))
            result = await asyncio.to_thread(engine.answer, question, features, prior, stop, emit, comparison, recall,
                                             save_views if folder else None)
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
                frame_number += 1
                if event.get("changed", True) or not frames:
                    view = View(frame_number, loop.time(), base64.b64decode(event["data"]))
                    frames.append(view)
                    if len(frame_jobs) < 2:
                        prepare_frame(view)
            elif kind == "timing" and diagnostic:
                metrics = {key: event[key] for key in ("first_audio_ms", "playback_stop_ms", "cancel_ack_ms")
                           if isinstance(event.get(key), (int, float))}
                diagnostic.log(turn, "timing", **metrics)
            elif kind == "audio":
                if turn not in recordings:
                    recordings.clear()
                buf = recordings.setdefault(turn, bytearray())
                if len(buf) < 16000 * 2 * 30:
                    buf.extend(base64.b64decode(event["data"]))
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
                    jobs[turn] = stop, asyncio.create_task(
                        run(turn, bytes(data), views, list(history), stop, typed, loop.time(), frame_number))
    finally:
        closing = True
        active = list(jobs.values())
        for flag, task in active:
            flag.set()
        if active:
            await asyncio.gather(*(task for _, task in active), return_exceptions=True)
        if frame_jobs:
            await asyncio.gather(*frame_jobs, return_exceptions=True)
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

