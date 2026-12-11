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

The local model chain uses English Whisper base for speech recognition, SmolVLM-256M-Instruct for visual reasoning and CMU Flite's SLT voice for short audio chunks. Model inference uses pretrained weights. The SmolVLM paper motivated a small vision model for shared hardware. The MiniCPM-o paper describes overlapping visual, speech and output processing. Here, the camera encoder runs before the turn ends, and recognition uses the complete audio buffered when a spoken turn ends. [SmolVLM research](https://arxiv.org/abs/2504.05299) and [MiniCPM-o research](https://arxiv.org/abs/2604.27393).

- static/mic.js captures 20 ms mono blocks at 16 kHz. static/app.js estimates the noise floor, retains pre-roll, and detects renewed speech after two above-threshold blocks. Once speech starts, a lower continuation threshold keeps quiet syllables in the same turn. The browser commits after 320 ms below the continuation threshold.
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

On 10 December 2026, with the old 160 ms endpoint and preview transcription, the laptop replayed one generated question against alternating red, blue and green squares. The client paced PCM, simulated the endpoint delay, and validated that received WAV chunks contained samples. All nine spoken answers identified the color correctly. From the end of the input fixture to the first complete WAV message, the median was 370 ms, range 325-584 ms. Eight of nine turns were under 500 ms. Raw measurements are in benchmark.jsonl.

In a separate descriptive-answer test the client sent cancel after its first audio chunk. The active generation acknowledged cancellation in 66 ms. The clock starts at the cancellation command. Microphone onset detection and physical speaker silence require a live test. The synthetic benchmark exercises the WebSocket, model and audio pipeline. It does not exercise Chrome's microphone detector or speaker hardware. Real-object accuracy, multi-turn scene descriptions and live interruption remain to be assessed during the joint demo.

## Scene-change follow-ups

The session remembers identified items separately from short conversational turns. After an identification, change the object and ask what changed. Previous-item questions use the saved label. A typed question uses the same camera and comparison pipeline and bypasses speech recognition. Typed timing starts at submission. Run memory_check.py with the server interpreter to exercise spoken and typed comparisons. The earlier nine-trial latency figures used Whisper tiny.en.

## Full-turn speech comparison

The browser replay on `meherangarh` used Whisper `base.en`, SmolVLM-256M-Instruct, and an RTX A6000. Chromium fed 20 ms blocks into the normal microphone handler at real-time speed. The recordings were synthetic and used three Flite voices. Each question also had one variant with 200 ms of inserted silence and one with a quieter tail. For the old pipeline, Whisper decoded both the exact preview and endpoint buffers from the same browser run. [Raw transcripts and timings](speech_benchmark.jsonl).

- One preview returned “What change?” and the matching endpoint buffer returned “What changed?” Both pause variants were split into two turns with the old endpoint. The new endpoint kept both variants in one turn on all three repetitions.
- The full-turn build recovered the expected words in 27 of 30 runs, ignoring punctuation. All three misses were “What change?” on the attenuated version of “What changed?”
- The median from the last fixture block to the first WAV received was 487 ms (388–579 ms), with 20 of 30 below 500 ms. The UI measures from the last block above its speech threshold and reported a median of about 555 ms (491–680 ms). The old pipeline had a 252 ms fixture-end median in ten runs, including the final fragments of the two split turns.
- A synthetic interruption started as the first audio chunk began playing. Chromium stopped its source in 20 ms and the backend acknowledged cancellation in 25 ms. One in-flight WAV arrived after local stop and was discarded. The separate descriptive-reply smoke test acknowledged cancellation 10 ms after the cancel command.
- The typed question “What am I holding?” returned “Pen.” at two framings of the same [public-domain photo](https://commons.wikimedia.org/wiki/File:Writers_hand_with_pen.JPG), replayed through Chromium’s camera input. The demo’s original pen frame and the physical microphone and speaker path still need live verification on `kabir`.

## Capture a live diagnostic session

Start the server with `DIAGNOSTICS_DIR="$PWD/.live-diagnostics" ASR_DIR=asr-base-en bash run.sh` and open [diagnostic mode](http://localhost:8765/?diagnostics=1) through the same tunnel. The server prints the new session directory when the camera and microphone start. Each session captures up to 12 turns. Stop and start the camera and microphone to begin a new session.

`whisper.wav` contains the PCM given to Whisper for a spoken turn. `vision-*.jpg` contains the selected frame or frames from the camera that produced the vision embeddings. `events.jsonl` links these inputs to the recognized text, streamed reply, frame age at turn submission, and browser timing. The first-audio timer starts at the last block the browser detects as speech for spoken turns and at submission for typed turns. Interruption timers use the browser’s estimated onset. The default application URL runs without diagnostic capture. The `.live-diagnostics` directory is ignored by Git.

When both encoders are busy, the server retains the most recent changed frame. A turn can wait for its selected frame to finish encoding. Run `python -m unittest test_frame_selection` with the server interpreter to check this case.
