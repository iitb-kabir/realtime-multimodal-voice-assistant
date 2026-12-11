"""Single-user, loopback-only server for an SSH-forwarded browser."""
import asyncio
import base64
import io
import json
import os
import re
import threading
from collections import deque
from dataclasses import dataclass, field

from aiohttp import web
from PIL import Image
from engine import Engine, ROOT
from diagnostics import Diagnostics
from moonshine_asr import MoonshineTurn
from visual_memory import VisualMemory, Fact, change_question, recall_question


IDENTIFICATION_QUESTION = re.compile(
    r"(?:what (?:object )?am i,? holding|what(?:['’]s| is) this|which object is this)[?!.]?", re.I)
SCENE_QUESTION = re.compile(
    r"(?:(?:what|hot|heart|part)(?: object)?|tell me which object) "
    r"(?:has )?change(?:d)?(?: in (?:the|my) camera view)?[?!.]?", re.I)


def is_complete_object_question(question, comparison):
    return bool(IDENTIFICATION_QUESTION.fullmatch(question) or
                (comparison and SCENE_QUESTION.fullmatch(question)))


@dataclass
class View:
    number: int
    received_at: float
    jpeg: bytes | None
    feature: asyncio.Task | None = None


@dataclass(frozen=True)
class AnswerContext:
    views: tuple[View, ...]
    history: tuple[tuple[str, str], ...]
    current: Fact | None
    previous: Fact | None

    def references_for(self, question):
        recall = (self.previous or self.current) if recall_question(question) else None
        comparison = self.current if change_question(question) and not recall else None
        return comparison, recall


@dataclass
class AnswerPreview:
    context: AnswerContext
    stop: threading.Event = field(default_factory=threading.Event)
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    question: str | None = None
    task: asyncio.Task | None = None

    def matches(self, question, context):
        if self.stop.is_set() or self.question is None or context != self.context:
            return False
        if self.task.done():
            if self.task.cancelled() or self.task.exception() is not None or self.task.result() is None:
                return False
        if question == self.question:
            return True
        # The comparison path runs the saved identification prompt on the latest frame.
        return bool(context.references_for(question)[0] and context.references_for(self.question)[0])


@dataclass
class Recording:
    speech: MoonshineTurn | None = None
    audio: bytearray = field(default_factory=bytearray)
    preview: AnswerPreview | None = None

    def cancel_preview(self):
        if self.preview:
            self.preview.stop.set()
            self.preview = None

    def cancel(self):
        if self.speech:
            self.speech.cancel()
        self.cancel_preview()


async def stream(request):
    if request.headers.get("Origin") and request.headers["Origin"] != "http://" + request.host:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=2**20)
    await ws.prepare(request)
    frames, history = deque(maxlen=2), deque(maxlen=3)
    last_answer_view = None
    memory = VisualMemory()
    recordings, jobs = {}, {}
    frame_jobs, speech_tasks = set(), set()
    encoder_slots = asyncio.Semaphore(2)
    closing = False
    engine = request.app["engine"]
    streaming_asr = getattr(engine, "streaming_asr", None)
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

    def speech_finished(task):
        speech_tasks.discard(task)
        if not task.cancelled():
            task.exception()  # A client can discard an unfinished recording.

    def current_views():
        if last_answer_view is not None:
            return last_answer_view, frames[-1]
        return tuple(frames)

    async def answer_question(question, context, stop, emit, comparison, recall, record_views=None):
        features = await asyncio.gather(*(prepare_frame(view) for view in context.views))
        return await asyncio.to_thread(engine.answer, question, features, context.history, stop, emit,
                                       comparison, recall, record_views)

    async def prepare_answer(audio, preview, turn, preview_id):
        def buffer(kind, **fields):
            if kind != "transcript":
                loop.call_soon_threadsafe(preview.events.put_nowait, (kind, fields))

        try:
            question = await asyncio.to_thread(engine.transcribe, audio, preview.stop)
            comparison, recall = preview.context.references_for(question)
            complete = is_complete_object_question(question, comparison)
            if preview.stop.is_set() or not (comparison or complete):
                return None
            preview.question = question
            if complete and isinstance(preview_id, int):
                outgoing.put_nowait(dict(type="preview_ready", turn=turn, preview=preview_id))
            return await answer_question(question, preview.context, preview.stop, buffer, comparison, recall,
                                         lambda count: buffer("vision_input", count=count))
        finally:
            preview.events.put_nowait(None)

    async def send():
        while True:
            event = await outgoing.get()
            await ws.send_json(event)
            if diagnostic and event["type"] in {"text", "done", "cancelled", "error"}:
                diagnostic.log(event["turn"], event["type"], text=event.get("text"))

    async def run(turn, recording, views, prior, stop, typed, received_at, requested_frame):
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
            if typed:
                question = typed
            else:
                audio = bytes(recording.audio)
                speech_task = recording.speech.finish() if recording.speech else None
                if folder:
                    await asyncio.to_thread(Diagnostics.save_audio, folder, audio)
                question = await speech_task if speech_task else await asyncio.to_thread(engine.transcribe, audio, stop)
            if folder:
                diagnostic.log(turn, "input_text", text=question)
            if stop.is_set():
                return
            print(f"turn {turn} heard {question!r}", flush=True)
            if not question.strip(" .?!").lower() or question.strip(" .?!").lower() in {"you", "oh", "mhm", "uh", "um"}:
                return
            context = AnswerContext(views, prior, memory.current, memory.previous)
            comparison, recall = context.references_for(question)
            preview = recording.preview if recording else None
            use_preview = preview and preview.matches(question, context)
            if folder:
                diagnostic.log(turn, "answer_path", path="prepared" if use_preview else "normal")
            if use_preview:
                emit("transcript", text=question)
                while (event := await preview.events.get()) is not None:
                    if stop.is_set():
                        return
                    kind, fields = event
                    if kind == "vision_input":
                        if folder:
                            await asyncio.to_thread(save_views, fields["count"])
                    else:
                        emit(kind, **fields)
                prepared = await preview.task
                result = (question, prepared[1]) if prepared else None
            else:
                if recording:
                    recording.cancel_preview()
                result = await answer_question(question, context, stop, emit, comparison, recall,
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
            if recording:
                recording.cancel()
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
                    for recording in recordings.values():
                        recording.cancel()
                    recordings.clear()
                    speech = streaming_asr.start_turn() if streaming_asr else None
                    if speech:
                        speech_tasks.add(speech.task)
                        speech.task.add_done_callback(speech_finished)
                    recordings[turn] = Recording(speech)
                recording = recordings[turn]
                remaining = 16000 * 2 * 30 - len(recording.audio)
                if remaining > 0:
                    chunk = base64.b64decode(event["data"])[:remaining]
                    recording.audio.extend(chunk)
                    if recording.speech:
                        recording.speech.feed(chunk)
            elif kind in ("preview", "resume") and not streaming_asr:
                recording = recordings.get(turn)
                if recording:
                    if kind == "resume":
                        recording.cancel_preview()
                    elif recording.audio and frames and recording.preview is None:
                        context = AnswerContext(current_views(), tuple(history), memory.current, memory.previous)
                        preview = AnswerPreview(context)
                        preview.task = asyncio.create_task(
                            prepare_answer(bytes(recording.audio), preview, turn, event.get("preview")))
                        speech_tasks.add(preview.task)
                        preview.task.add_done_callback(speech_finished)
                        recording.preview = preview
            elif kind == "cancel":
                recording = recordings.pop(turn, None)
                if recording:
                    recording.cancel()
                if turn in jobs:
                    stop, _, recording = jobs[turn]
                    stop.set()
                    if recording:
                        recording.cancel()
                else:
                    outgoing.put_nowait(dict(type="cancelled", turn=turn))
            elif kind in ("end", "question"):
                recording = recordings.pop(turn, None)
                typed = str(event.get("text", "")).strip()[:240] if kind == "question" else ""
                if typed and recording:
                    recording.cancel()
                    recording = None
                if (not typed and not (recording and recording.audio)) or not frames:
                    if recording:
                        recording.cancel()
                    outgoing.put_nowait(dict(type="error", turn=turn, text="A camera frame and speech are required."))
                elif turn not in jobs:
                    stop = threading.Event()
                    task = asyncio.create_task(
                        run(turn, recording, current_views(), tuple(history), stop, typed, loop.time(), frame_number))
                    jobs[turn] = stop, task, recording
                elif recording:
                    recording.cancel()
    finally:
        closing = True
        for recording in recordings.values():
            recording.cancel()
        active = list(jobs.values())
        for flag, _, recording in active:
            flag.set()
            if recording:
                recording.cancel()
        if active:
            await asyncio.gather(*(task for _, task, _ in active), return_exceptions=True)
        if speech_tasks:
            await asyncio.gather(*speech_tasks, return_exceptions=True)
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
    app["engine"].warmup()
    app.router.add_get("/ws", stream)
    app.router.add_get("/", index)
    app.router.add_static("/static/", ROOT / "static")
    web.run_app(app, host="127.0.0.1", port=int(os.getenv("PORT", "8765")))

