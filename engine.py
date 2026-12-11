"""Offline streaming inference. All models stay warm across turns."""
import base64
import ctypes as C
import io
import os
import queue
import re
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (AutoProcessor, AutoModelForVision2Seq, WhisperForConditionalGeneration,
                          GenerationConfig, WhisperConfig, WhisperProcessor, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList)
from visual_memory import change_question, compare_labels

ROOT = Path(__file__).resolve().parent


class Flite:
    def __init__(self):
        self.lib = C.CDLL("libflite.so.1", mode=C.RTLD_GLOBAL)
        self.lib.flite_init()
        self.voice_lib = C.CDLL("libflite_cmu_us_slt.so.1")
        register = self.voice_lib.register_cmu_us_slt
        register.argtypes = [C.c_char_p]
        register.restype = C.c_void_p
        self.voice = register(None)
        self.lib.flite_text_to_speech.argtypes = [C.c_char_p, C.c_void_p, C.c_char_p]
        self.lib.flite_text_to_speech.restype = C.c_float

    def speak(self, text):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            self.lib.flite_text_to_speech(text.encode(), self.voice, os.fsencode(f.name))
            return Path(f.name).read_bytes()


class StopOnEvent(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class Engine:
    def __init__(self):
        backend = os.environ.get("ASR_BACKEND", "whisper")
        if backend not in {"whisper", "moonshine"}:
            raise ValueError("ASR_BACKEND must be whisper or moonshine")
        self.device = torch.device("cuda")
        self.dtype = torch.float16
        self.processor = AutoProcessor.from_pretrained(ROOT / "vision", do_image_splitting=False)
        self.model = AutoModelForVision2Seq.from_pretrained(ROOT / "vision", torch_dtype=self.dtype).to(self.device).eval()
        self.tts = Flite()
        self.lock = threading.Lock()
        self.streaming_asr = None
        if backend == "moonshine":
            from moonshine_asr import MoonshineASR

            checkpoint = (ROOT / os.environ.get("MOONSHINE_MODEL_DIR", "asr-moonshine")).resolve()
            self.streaming_asr = MoonshineASR(checkpoint)
        else:
            self._load_whisper()

    def warmup(self):
        # Prime first-use CUDA kernels before accepting the first microphone turn.
        stop = threading.Event()
        question = "What am I holding?"
        if self.streaming_asr is None:
            with wave.open(io.BytesIO(self.tts.speak(question))) as wav:
                self.transcribe(wav.readframes(wav.getnframes()), stop)
        frame = self.encode_frame(Image.new("RGB", (384, 288)))
        self.answer(question, (frame,), (), stop, lambda *args, **kwargs: None)

    def _load_whisper(self):
        asr_dir = (ROOT / os.environ.get("ASR_DIR", "asr-base-en")).resolve()
        asr_config = WhisperConfig.from_pretrained(asr_dir)
        asr_identity = asr_config.name_or_path or asr_config.model_type
        self.asr_processor = WhisperProcessor.from_pretrained(asr_dir)
        self.asr_lock = threading.Lock()
        self.whisper_ct2 = None
        runtime = "PyTorch CUDA"
        if checkpoint := os.getenv("WHISPER_CT2_DIR"):
            import ctranslate2

            ct2_dir = (ROOT / checkpoint).resolve()
            self.whisper_ct2 = ctranslate2.models.Whisper(str(ct2_dir), device="cuda", compute_type="float16")
            config = GenerationConfig.from_pretrained(asr_dir)
            self.whisper_prompt = [config.decoder_start_token_id, config.no_timestamps_token_id]
            self.whisper_suppressed = config.suppress_tokens
            runtime = f"CTranslate2 CUDA FP16 from {ct2_dir}"
        else:
            self.asr = WhisperForConditionalGeneration.from_pretrained(
                asr_dir, config=asr_config, dtype=self.dtype).to(self.device).eval()
        print(f"Whisper checkpoint {asr_dir} ({asr_identity}, "
              f"{asr_config.encoder_layers} encoder / {asr_config.decoder_layers} decoder layers, "
              f"{runtime})", flush=True)

    @torch.inference_mode()
    def encode_frame(self, image):
        batch = self.processor.image_processor(image, do_image_splitting=False, return_tensors="pt")
        return self.model.get_image_features(batch.pixel_values.to(self.device, self.dtype),
                                             batch.pixel_attention_mask.to(self.device))

    @torch.inference_mode()
    def transcribe(self, audio, stop):
        samples = np.frombuffer(audio, dtype="<i2").astype("float32") / 32768
        if self.whisper_ct2 is not None:
            from ctranslate2 import StorageView

            batch = self.asr_processor(samples, sampling_rate=16000, return_tensors="np")
            features = StorageView.from_array(batch.input_features)
            with self.asr_lock:
                if stop.is_set():
                    return ""
                result = self.whisper_ct2.generate(features, [self.whisper_prompt], beam_size=1,
                                                   max_length=80, suppress_tokens=self.whisper_suppressed)
            if stop.is_set():
                return ""
            return self.asr_processor.tokenizer.decode(result[0].sequences_ids[0], skip_special_tokens=True).strip()
        batch = self.asr_processor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with self.asr_lock:
            if stop.is_set():
                return ""
            ids = self.asr.generate(batch.input_features.to(self.device, self.dtype), attention_mask=batch.attention_mask.to(self.device), max_new_tokens=80,
                                    stopping_criteria=StoppingCriteriaList([StopOnEvent(stop)]))
        return self.asr_processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def answer(self, question, images, history, stop, emit, anchor=None, recall=None, record_views=None):
        with self.lock:
            if stop.is_set():
                return None
            criteria = StoppingCriteriaList([StopOnEvent(stop)])
            if stop.is_set() or not question:
                return None
            emit("transcript", text=question)
            context = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
            comparison = re.search(r"\b(changed?|before|earlier|previous\w*|used to|instead|different|last object)\b", question, re.I)
            followup = re.search(r"\b(it|that|those|again|you said|what about)\b", question, re.I)
            if recall or (anchor is None and change_question(question)):
                answer = (f"Earlier: {recall.label}." if recall else
                          "Show me the first object and ask what you're holding. Then swap it and ask what changed.")
                audio = self.tts.speak(answer)
                if not stop.is_set():
                    emit("text", text=answer)
                    emit("audio", data=base64.b64encode(audio).decode())
                    return (question, answer)
                return None
            paired = anchor is not None
            if paired:
                visual_question, previous_answer = anchor.prompt, anchor.label
                images = images[-1:]
                context = ""
            else:
                visual_question = question
            if not comparison:
                images = images[-1:]
            if not (comparison or followup):
                context = ""
            content = []
            for i, image in enumerate(images):
                content.extend([{"type":"text","text":"Current view:" if i == len(images)-1 else "Previous view:"}, {"type":"image"}])
            content.append({"type":"text","text":f"{context}\nUser: {visual_question}\nAnswer briefly using the camera views."})
            prompt = self.processor.apply_chat_template([{"role":"user","content":content}], add_generation_prompt=True)
            processor = self.processor
            wrapper = (processor.fake_image_token + processor.global_image_tag +
                       processor.image_token * processor.image_seq_len + processor.fake_image_token)
            inputs = processor.tokenizer(prompt.replace(processor.image_token, wrapper), return_tensors="pt").to(self.device)
            if record_views:
                record_views(len(images))
            inputs["image_hidden_states"] = torch.cat(images)
            streamer = TextIteratorStreamer(self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
            errors = queue.Queue()
            def generate():
                try:
                    with torch.inference_mode():
                        self.model.generate(**inputs, streamer=streamer, max_new_tokens=55, do_sample=False,
                                            stopping_criteria=criteria)
                except Exception as exc:
                    errors.put(exc)
                    streamer.end()
            worker = threading.Thread(target=generate)
            worker.start()
            pieces, phrase = [], ""
            def speak(chunk):
                wav = self.tts.speak(chunk)
                if not stop.is_set():
                    emit("audio", data=base64.b64encode(wav).decode())
            try:
                for token in streamer:
                    if stop.is_set():
                        break
                    if paired:
                        pieces.append(token)
                        continue
                    pieces.append(token)
                    phrase += token
                    if token:
                        emit("text", text=token)
                    if phrase.strip() and (len(phrase.split()) >= 4 or phrase.rstrip().endswith((".", "?", "!", ","))):
                        speak(phrase.strip())
                        phrase = ""
                if paired and not stop.is_set():
                    current = "".join(pieces).strip()
                    if current:
                        phrase = compare_labels(previous_answer, current)
                        pieces = [phrase]
                        emit("text", text=phrase)
                if phrase.strip() and not stop.is_set():
                    speak(phrase.strip())
            finally:
                worker.join()
                torch.cuda.synchronize()
            if not errors.empty():
                raise errors.get()
            return (question, "".join(pieces).strip()) if not stop.is_set() else None
