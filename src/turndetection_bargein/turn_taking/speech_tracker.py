"""Turns the caller's audio into "sounds": when each one began, and when it ended.

A sound is a stretch of speech with no gap longer than JOIN_MS, so the tiny silences inside
words don't split it. Clicks shorter than MIN_MS don't count as sounds at all.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

MIN_MS = 80  # shorter than this is a click, not a voice
JOIN_MS = 200


class VoiceDetector(Protocol):
    WINDOW_MS: float

    def push(self, pcm: np.ndarray) -> list[float]: ...


@dataclass
class Sound:
    number: int
    start_ms: float
    end_ms: float  # the end of its last bit of speech so far
    voiced_ms: float = 0.0

    @property
    def length_ms(self) -> float:
        return self.end_ms - self.start_ms


class SpeechTracker:
    def __init__(self, detector: VoiceDetector, speech_score: float = 0.5) -> None:
        self.detector = detector
        self.start_score = speech_score
        # Speech has to fade clearly before it counts as over, or a soft syllable would end it.
        self.stop_score = max(0.1, speech_score - 0.15)
        self.now_ms = 0.0  # audio heard so far
        self.sound: Sound | None = None  # the latest one, whether or not it has ended
        self.voice_now = False  # the very last window had a voice in it, confirmed or not
        self._heard_ms = 0.0  # audio the detector has judged; it works in its own windows
        self._maybe: Sound | None = None
        self._count = 0

    def push(self, frame: np.ndarray) -> Sound | None:
        """Listen to one more frame. Returns a sound at the moment it's confirmed as one."""
        told_ms, self.now_ms = self.now_ms, self.now_ms + len(frame) / 8
        confirmed = None
        for chance in self.detector.push(frame):
            confirmed = self._window(chance, told_ms) or confirmed
        return confirmed

    @property
    def quiet_ms(self) -> float:
        """How long the caller has been quiet, from the end of their last speech."""
        return self.now_ms - self.sound.end_ms if self.sound else self.now_ms

    def _window(self, chance: float, told_ms: float) -> Sound | None:
        start = self._heard_ms
        end = self._heard_ms = start + self.detector.WINDOW_MS
        self.voice_now = chance >= (self.stop_score if self.voice_now else self.start_score)
        if not self.voice_now:
            if self._maybe and end - self._maybe.end_ms >= JOIN_MS:
                self._maybe = None
            return None

        # Judged by the quiet that others have already seen in `quiet_ms`, not by this window.
        # They act on a pause of JOIN_MS, so from then on it can't be joined any more.
        ongoing = self.sound if self.sound and told_ms - self.sound.end_ms < JOIN_MS else None
        sound = ongoing or self._maybe
        if sound is None:
            sound = self._maybe = Sound(number=0, start_ms=start, end_ms=end)
        sound.end_ms = end
        sound.voiced_ms += self.detector.WINDOW_MS
        if sound is self._maybe and sound.voiced_ms >= MIN_MS:
            self._maybe = None
            self._count += 1
            sound.number = self._count
            self.sound = sound
            return sound
        return None
