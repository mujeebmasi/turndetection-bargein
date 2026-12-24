"""The log of a live call: everything the engine was given, frame by frame.

That's enough to run the call again. It gives the same decisions at the same moments, down to
the sample.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from turndetection_bargein.audio import SILENCE
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.engine import Engine
from turndetection_bargein.turn_taking.messages import ClearAudio, Command, Message, PlayAudio
from turndetection_bargein.turn_taking.models import SmartTurn, SpeechDetector


@dataclass
class CallLog:
    """Everything the engine was given. Enough to run the call again, exactly."""

    settings: Settings
    options: dict
    frames: list[np.ndarray] = field(default_factory=list)
    messages: list[tuple[int, Message]] = field(default_factory=list)  # (before which frame, what)

    def engine(self) -> Engine:
        scorer = SmartTurn(threads=4) if self.settings.smart_turn else None
        return Engine(self.settings, SpeechDetector(), scorer, **self.options)

    def rerun(self) -> tuple[Engine, np.ndarray]:
        """The same call again. Returns the engine, and what the caller would have heard."""
        engine, caller_ear = self.engine(), CallerEar()
        messages = deque(self.messages)
        for number, frame in enumerate(self.frames):
            caller_ear.listen()
            while messages and messages[0][0] == number:
                engine.tell(messages.popleft()[1])
            caller_ear.take(engine.step(frame))
        return engine, caller_ear.heard()


class CallerEar:
    """The caller's end of the line: plays what it's sent, one frame every 20 ms."""

    def __init__(self) -> None:
        self._waiting: deque[np.ndarray] = deque()
        self._heard: list[np.ndarray] = []

    def listen(self) -> None:
        self._heard.append(self._waiting.popleft() if self._waiting else SILENCE)

    def take(self, commands: list[Command]) -> None:
        for command in commands:
            if isinstance(command, PlayAudio):
                self._waiting.append(command.frame)
            elif isinstance(command, ClearAudio):
                self._waiting.clear()

    def heard(self) -> np.ndarray:
        return np.concatenate(self._heard) if self._heard else np.zeros(0, dtype=np.int16)
