"""Opt-in, session-local snapshots of the inputs that actually reach inference."""
import json
import tempfile
import wave
from pathlib import Path


class Diagnostics:
    def __init__(self, directory):
        root = Path(directory).expanduser()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="session-", dir=root))
        self.turns = {}
        print(f"Diagnostic capture directory: {self.directory}", flush=True)

    def start(self, turn, mode, requested_frame):
        if len(self.turns) >= 12 or turn in self.turns:
            return None
        folder = self.directory / f"turn-{len(self.turns) + 1:02d}"
        folder.mkdir()
        self.turns[turn] = folder
        self.log(turn, "start", mode=mode, requested_frame=requested_frame)
        return folder

    def log(self, turn, event, **fields):
        if turn in self.turns:
            with (self.turns[turn] / "events.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(event=event, turn=turn, **fields)) + "\n")

    @staticmethod
    def save_audio(folder, audio):
        with wave.open(str(folder / "whisper.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(audio)
