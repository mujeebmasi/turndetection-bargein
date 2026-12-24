"""Made-up audio and a tiny shell that runs the engine over it."""

from collections import deque

import numpy as np

from turndetection_bargein.audio import FRAME_MS, SILENCE, frames, ms_to_samples
from turndetection_bargein.settings import Settings
from turndetection_bargein.stress_test.made_up_calls import LoudnessDetector
from turndetection_bargein.turn_taking.engine import Engine
from turndetection_bargein.turn_taking.messages import (
    ClearAudio,
    Command,
    Message,
    PlayAudio,
    PrepareReply,
    ReplyPart,
)
from turndetection_bargein.turn_taking.playback import SpeechPiece


def voice(ms: float, seed: int = 1, level: int = 3000) -> np.ndarray:
    """Loud noise: "speech" as far as LoudnessDetector can tell. Every seed is different."""
    rng = np.random.default_rng(seed)
    return rng.integers(-level, level, ms_to_samples(ms), dtype=np.int16)


def quiet(ms: float) -> np.ndarray:
    return np.zeros(ms_to_samples(ms), dtype=np.int16)


class Scores:
    """A Smart Turn that says what it's told to, one score per pause."""

    def __init__(self, *scores: float) -> None:
        self.scores = list(scores)
        self.heard: list[np.ndarray] = []

    def score(self, audio: np.ndarray) -> float:
        self.heard.append(audio)
        return self.scores.pop(0)


class Call:
    """Runs an engine: `hear` is the caller's side, `answers` is what the agent will say."""

    def __init__(
        self, settings: Settings, scorer=None, think_ms: float = 0, window_ms=FRAME_MS, **options
    ) -> None:
        options.setdefault("opens", False)
        detector = LoudnessDetector(window_ms=window_ms)
        self.engine = Engine(settings, detector, scorer, **options)
        self.think_ms = think_ms
        self.answers: deque[SpeechPiece | list[SpeechPiece]] = deque()
        self.thinks: list[tuple[float, PrepareReply]] = []
        self.commands: list[tuple[float, Command]] = []
        self.heard: list[np.ndarray] = []  # what came out of the caller's phone
        self._far_end: deque[np.ndarray] = deque()
        self._due: list[tuple[float, Message]] = []

    def will_say(self, *pieces: SpeechPiece) -> None:
        self.answers.append(list(pieces))

    def hear(self, *audio: np.ndarray) -> "Call":
        for frame in frames(np.concatenate(audio)):
            now = self.engine.now_ms
            self.heard.append(self._far_end.popleft() if self._far_end else SILENCE)
            for due, message in [item for item in self._due if item[0] <= now]:
                self.engine.tell(message)
                self._due.remove((due, message))
            for command in self.engine.step(frame):
                self._obey(command)
        return self

    def _obey(self, command: Command) -> None:
        now = self.engine.now_ms
        self.commands.append((now, command))
        if isinstance(command, PlayAudio):
            self._far_end.append(command.frame)
        elif isinstance(command, ClearAudio):
            self._far_end.clear()
        elif isinstance(command, PrepareReply):
            self.thinks.append((now, command))
            if self.answers:
                pieces = self.answers[0] if command.why == "turn" else self.answers.popleft()
                messages = [ReplyPart(command.reply_id, piece) for piece in pieces]
                messages.append(ReplyPart(command.reply_id, last=True))
                self._due += [(now + self.think_ms, message) for message in messages]

    def heard_audio(self) -> np.ndarray:
        return np.concatenate(self.heard)

    def heard_voice(self) -> np.ndarray:
        """Only the frames with sound in them, end to end."""
        loud = [frame for frame in self.heard if frame.any()]
        return np.concatenate(loud) if loud else np.zeros(0, dtype=np.int16)

    def times(self, what: str) -> list[float]:
        return [event.at_ms for event in self.engine.events if event.what == what]

    def details(self, what: str) -> list[dict]:
        return [event.detail for event in self.engine.events if event.what == what]
