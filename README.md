# Camera Voice Assistant

English webcam and microphone assistant running on a shared NVIDIA RTX A6000. The browser connects to a loopback-only Python service through SSH. Camera and microphone capture begin when the user clicks Start. Media and conversation history are held in memory for the session.

## Run on kabir

The checkpoints and runtime are already present. The server and tunnel may already be running. To restart after closing them, run on the server:

```sh
cd /data1/nasiruddink/wip_assig
nvidia-smi
CUDA_VISIBLE_DEVICES=1 bash run.sh
```

On the laptop run:

```sh
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 kabir
```

Open [the assistant](http://localhost:8765/) in Chrome. Click **Start camera and mic** and allow access. Show an object, ask what it is, swap it for another object and ask what changed. Ask for a description long enough to interrupt. Speak over the answer and watch the playback and server timing fields. A headset helps separate the assistant's voice from the user's speech.

## Design and research

The local model chain uses English Whisper base for speech recognition, SmolVLM-256M-Instruct for visual reasoning and CMU Flite's SLT voice for short audio chunks. Model inference uses pretrained weights. The SmolVLM paper motivated a small vision model for shared hardware. The MiniCPM-o paper describes overlapping visual, speech and output processing. Here, the camera encoder runs before the turn ends, and recognition starts during a tentative pause. [SmolVLM research](https://arxiv.org/abs/2504.05299) and [MiniCPM-o research](https://arxiv.org/abs/2604.27393).

- static/mic.js captures 20 ms mono blocks at 16 kHz. static/app.js estimates the noise floor, retains pre-roll, and detects renewed speech after two above-threshold blocks. At 40 ms of silence it requests a tentative transcript. Speech resumption invalidates it. The browser commits a turn after 160 ms of silence.
- Chrome compares small RGB thumbnails at 4 Hz. Changed frames are encoded on the server before the user finishes speaking. The browser sends a heartbeat frame after four seconds. The server holds two recent scene embeddings and three completed question-answer pairs. Current-view questions use the latest frame. A simple English phrase matcher selects earlier context for follow-ups and scene comparisons.
- server.py receives events while engine.py runs GPU inference in worker threads. The vision model streams decoded words. Flite returns WAV audio at punctuation or after four words. Chrome queues audio chunks by response ID.
- On interruption the browser stops scheduled audio and discards later chunks for that turn. The backend checks a cancellation flag during generation and synchronizes GPU work before acknowledging an active generation stop.
- The UI estimates speech boundaries and playback-stop command timing. Speaker hardware buffering, echo and microphone noise can change the audible result.

## Reproduce the environment

Tested on Linux with Python 3.10, PyTorch 2.7.1+cu118, torchvision 0.22.1, transformers 4.57.3, aiohttp 3.13.2, numpy 2.1.2 and Pillow 11.3.0. Install a compatible CUDA build of PyTorch and torchvision. Install the listed Python packages and the distribution's libflite1 library, including the CMU US SLT voice. Set PYTHON to the intended interpreter when using run.sh on another machine.

Download the following checkpoints into directories beside engine.py on a machine with Hugging Face access. Copy the two directories to the project folder if the server is offline. Only the root-level JSON, text and Safetensors files are used.

```sh
hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 --include '*.json' '*.txt' 'model.safetensors' --local-dir vision
hf download openai/whisper-base.en --revision 911407f4214e0e1d82085af863093ec0b66f9cd6 --include '*.json' '*.txt' 'model.safetensors' --local-dir asr-base-en
PYTHON=python CUDA_VISIBLE_DEVICES=0 bash run.sh
```

## Reproduce the measurements

With the service running and tunnel open, run the following from the laptop. The client benchmark needs aiohttp, numpy and Pillow. The supplied audio files are synthetic speech.

```sh
python smoke.py --fixture square-question.pcm --realtime --runs 9
python smoke.py --fixture description.pcm --realtime --runs 0 --interrupt-after-audio
```

On 10 December 2026 the laptop replayed one generated question against alternating red, blue and green squares. The client paced PCM, simulated the endpoint delay, and validated that received WAV chunks contained samples. All nine spoken answers identified the color correctly. From the end of the input fixture to the first complete WAV message, the median was 370 ms, range 325-584 ms. Eight of nine turns were under 500 ms. Raw measurements are in benchmark.jsonl.

In a separate descriptive-answer test the client sent cancel after its first audio chunk. The active generation acknowledged cancellation in 66 ms. The clock starts at the cancellation command. Microphone onset detection and physical speaker silence require a live test. The synthetic benchmark exercises the WebSocket, model and audio pipeline. It does not exercise Chrome's microphone detector or speaker hardware. Real-object accuracy, multi-turn scene descriptions and live interruption remain to be assessed during the joint demo.

## Scene-change follow-ups

The session remembers identified items separately from short conversational turns. After an identification, change the object and ask what changed. Previous-item questions use the saved label. A typed question uses the same camera and comparison pipeline and bypasses speech recognition. Typed timing starts at submission. Run memory_check.py with the server interpreter to exercise spoken and typed comparisons. The earlier nine-trial latency figures used Whisper tiny.en.
