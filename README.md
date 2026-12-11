# Real-Time Multimodal Voice Assistant

Ask questions about a live camera view by speaking or typing. The assistant can identify an object, remember it across turns, and describe a swap. Speak while it is answering to interrupt playback and generation. The pipeline runs locally with Whisper `base.en`, SmolVLM-256M-Instruct, and Flite.

## Run the demo

From the project directory on the GPU server, activate the Python environment and run:

```sh
PORT=8765 CUDA_VISIBLE_DEVICES=0 PYTHON="$(command -v python)" bash run.sh
```

From your laptop, replace `gpu-host` with your SSH hostname:

```sh
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 gpu-host
```

Open [the assistant](http://localhost:8765/) in Chrome and click **Start camera and mic**. Show one object and ask “What am I holding?” After the reply, replace it with another object and ask “What changed?” To test interruption, ask for a longer description and speak while it is playing. The startup log identifies the loaded speech checkpoint and runtime.

## Install dependencies and checkpoints

Use Linux, Python 3.10, and an NVIDIA GPU. Install the system Flite library `libflite.so.1` and its CMU US SLT voice `libflite_cmu_us_slt.so.1`. The tested PyTorch build uses CUDA 11.8.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install transformers==4.57.3 aiohttp==3.13.2 numpy==2.1.2 Pillow==11.3.0
hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 --include '*.json' '*.txt' 'model.safetensors' --local-dir vision
hf download openai/whisper-base.en --revision 911407f4214e0e1d82085af863093ec0b66f9cd6 --include '*.json' '*.txt' 'model.safetensors' --local-dir asr-base-en
```

Model downloads require network access. Once the checkpoint directories are in place, `run.sh` loads them offline.

### Optional CTranslate2 runtime

CTranslate2 runs an FP16 conversion of the same Whisper checkpoint. Make CUDA 12 and cuDNN 9 libraries available to the process, alongside the libraries used by your PyTorch build.

```sh
python -m pip install ctranslate2==4.9.2
ct2-transformers-converter --model asr-base-en --output_dir asr-base-en-ct2 --quantization float16
PORT=8765 CUDA_VISIBLE_DEVICES=0 PYTHON="$(command -v python)" \
  ASR_BACKEND=whisper ASR_DIR=asr-base-en WHISPER_CT2_DIR=asr-base-en-ct2 bash run.sh
```

Omit `WHISPER_CT2_DIR` to use the default PyTorch runtime.

### Optional Moonshine backend

Moonshine English Small Streaming processes microphone audio on the CPU and finalizes the transcript at the 320 ms browser endpoint. Vision and speech synthesis still use SmolVLM and Flite.

```sh
python -m pip install moonshine-voice==0.1.6
moonshine_checkpoint=$(python -c 'from moonshine_voice import ModelArch, get_model_for_language; print(get_model_for_language("en", ModelArch.SMALL_STREAMING)[0])')
PORT=8765 CUDA_VISIBLE_DEVICES=0 PYTHON="$(command -v python)" \
  ASR_BACKEND=moonshine MOONSHINE_MODEL_DIR="$moonshine_checkpoint" bash run.sh
```

A checkpoint saved as `asr-moonshine/` also works without setting `MOONSHINE_MODEL_DIR`.

## How it works

- **Capture.** The browser streams 20 ms microphone blocks and uses an adaptive energy threshold for speech detection. It compares webcam thumbnails at 4 Hz and sends useful frames for background encoding. The server keeps two recent views and a short conversation history.
- **Speech endpoint.** With Whisper, a tentative transcript after 100 ms of quiet can start preparing an object answer. The browser can commit from 180 ms if it receives confirmation of a complete question. The fallback is 320 ms. At commit the server transcribes all the captured audio and checks the final question and context before using a prepared answer.
- **Vision and audio.** Scene comparisons reuse the original object question and compare the result against the saved label. Phone aliases such as “cell phone” and “smartphone” count as the same object. Flite converts streamed text phrases to WAV chunks.
- **Interruption.** The browser stops queued audio on new speech and sends a cancellation event. The server checks the cancellation flag during vision generation and acknowledges the stop.

## Latency and validation

The target is **under 500 ms** from the browser's last detected speech block to the first WAV received, with interruption **within 150 ms**. Typed timing starts at submission. For spoken turns the **First WAV** display applies a −150 ms offset. Use its tooltip or the diagnostic `first_audio_ms` field for the measured time and for all target checks.

The CTranslate2 build replayed recorded questions and object frames through Chromium on a shared RTX A6000. Each identification and swap answer was correct. The scene questions sometimes had transcription errors such as “Heart changed” but still produced the expected swap answer.

| Replayed question | Correct replies under 500 ms | Measured first WAV |
| --- | ---: | ---: |
| What am I holding? | 12/12 | 408–457 ms |
| What changed? | 6/6 | 445–473 ms |
| What object changed in the camera view? | 5/6 | 471–534 ms |

A synthetic quiet-tail replay reached 903 ms. In a separate browser interruption test, local playback stopped in 40 ms and the server acknowledged cancellation in 71 ms. The browser replays use recorded or synthetic inputs. Live microphone, network, GPU load, and speaker buffering can affect the result.

Run the checks from the project directory:

```sh
python -m unittest discover -v
python smoke.py --fixture square-question.pcm --realtime --runs 9
python smoke.py --fixture description.pcm --realtime --runs 0 --interrupt-after-audio
python memory_check.py
```

The smoke client uses WebSocket fixtures and a fixed 320 ms endpoint. Its clock and inputs differ from the browser tests above. [Earlier WebSocket results](benchmark.jsonl) and [browser speech endpoint results](speech_benchmark.jsonl) are included as historical references.

## Capture diagnostics

Set `DIAGNOSTICS_DIR="$PWD/.live-diagnostics"` when starting the server and open [diagnostic mode](http://localhost:8765/?diagnostics=1). The server prints the session directory. Each session can save up to 12 turns with:

- `events.jsonl` with the transcript, streamed reply, measured first-audio and interruption timings, and selected frame metadata.
- `whisper.wav` with the captured PCM for spoken turns.
- `vision-*.jpg` with the frames selected for inference.

The ignored `.live-diagnostics/` directory can contain microphone recordings and webcam frames. The app runs without saving diagnostics at the regular URL.
