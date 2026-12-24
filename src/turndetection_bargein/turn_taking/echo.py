"""Tells the caller's voice apart from the agent's own voice coming back.

On a loudspeaker, the caller's microphone picks up the agent too. Without some care the agent
hears itself, takes that for an interruption, and stops, over and over. Two things give an
echo away while the agent is talking, and for a moment after:

- It's faint: far below the caller's usual loudness.
- It matches. We know exactly what the agent just said, so we slide that along what we hear.
  A perfect match scores 1. On the built-in callers, 99 of 100 looks at a person score below
  0.42. The few that reach 0.55 come alone, so it takes two in a row to be an echo.
"""

from collections import deque

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS, SILENCE, ms_to_samples, rms

FAINT = 0.2  # of the caller's usual loudness: 14 dB below it
FAINT_AT_FIRST = 400.0  # before they've said anything: about -38 dBFS
FAINT_TAIL_MS = 400
ALIKE = 0.55
WINDOW_MS = 200  # how much of what's heard is compared
# How far back in what was said to look. Over a mobile network and an ocean an echo can come
# back more than a second later. This is the most that costs nothing extra: together with the
# window it just fits a Fourier transform of 16,384 samples.
HISTORY_MS = 1840


class EchoFilter:
    def __init__(self) -> None:
        self._usual: deque[float] = deque(maxlen=250)  # the last five seconds they spoke
        self._said = np.zeros(ms_to_samples(HISTORY_MS), dtype=np.float32)
        self._heard = np.zeros(ms_to_samples(WINDOW_MS), dtype=np.float32)
        self._since_ms = float(HISTORY_MS)  # since the agent was last talking
        self._matches = 0  # in a row

    def clean(self, frame: np.ndarray, playing: np.ndarray | None) -> np.ndarray:
        """The frame, or silence if it's echo. `playing` is what the caller hears just now."""
        _append(self._said, SILENCE if playing is None else playing)
        _append(self._heard, frame)
        self._since_ms = 0.0 if playing is not None else self._since_ms + FRAME_MS
        if self._since_ms >= HISTORY_MS - WINDOW_MS:
            return frame
        loudness = rms(frame)
        faint = FAINT * float(np.median(self._usual)) if self._usual else FAINT_AT_FIRST
        if loudness < faint and self._since_ms < FAINT_TAIL_MS:
            return SILENCE
        # A person can match by chance, but for one frame. An echo goes on matching.
        self._matches = self._matches + 1 if loudness > 30 and self._alike() >= ALIKE else 0
        return SILENCE if self._matches > 1 else frame

    def learn(self, frame: np.ndarray) -> None:
        """This frame has the caller's voice in it. Remember how loud they are."""
        if self._since_ms >= HISTORY_MS - WINDOW_MS:
            self._usual.append(rms(frame))

    def _alike(self) -> float:
        """How well what's heard matches something the agent just said, from 0 to 1."""
        # Taking differences plays down the low hum that all voices share.
        heard = self._heard[1:] - 0.95 * self._heard[:-1]
        said = self._said[1:] - 0.95 * self._said[:-1]
        size = 1 << (len(said) + len(heard)).bit_length()
        both = np.fft.irfft(np.conj(np.fft.rfft(heard, size)) * np.fft.rfft(said, size), size)
        matches = np.abs(both[: len(said) - len(heard) + 1])
        power = np.concatenate([[0.0], np.cumsum(said.astype(np.float64) ** 2)])
        power = power[len(heard) :] - power[: -len(heard)]
        # Where the agent was as good as silent there's nothing to match.
        loud_enough = np.maximum(power, 0.05 * max(1.0, float(power.max())))
        return float((matches / np.sqrt(loud_enough * max(1.0, float(heard @ heard)))).max())


def _append(buffer: np.ndarray, frame: np.ndarray) -> None:
    buffer[:-FRAME] = buffer[FRAME:]
    buffer[-FRAME:] = frame
