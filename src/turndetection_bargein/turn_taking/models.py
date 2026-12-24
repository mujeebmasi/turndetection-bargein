"""The two small models that listen to the caller. Both run on a CPU in milliseconds.

- SpeechDetector (Silero VAD): is someone speaking in this slice of audio?
- SmartTurn (Pipecat's Smart Turn v3.2): the caller went quiet; do they sound finished,
  or did they stop in the middle of a sentence?

Pipecat and LiveKit agents are built on the same kind of pair, which is what makes a
setting found here carry over to them.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime

from turndetection_bargein.audio import RATE, resample, to_float

WEIGHTS = Path(__file__).parent / "weights"
SMART_TURN = "smart_turn_v3.2.onnx"
KEPT_SCORES = Path(__file__).parent.parent / "calls" / "callers" / "heard" / "scores.json"


@cache
def _session(name: str, threads: int = 1) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    # Smart Turn's weights are 8-bit numbers. Without this, multiplying them can overflow on
    # processors that lack one instruction (VNNI), and they'd give other scores than the rest.
    options.add_session_config_entry("session.x64quantprecision", "1")
    return onnxruntime.InferenceSession(
        str(WEIGHTS / name), sess_options=options, providers=["CPUExecutionProvider"]
    )


class SpeechDetector:
    """Streaming speech detection. Feed it audio in order; it remembers what came before."""

    WINDOW = 256  # 32 ms at 8 kHz, the size Silero was trained on
    WINDOW_MS = WINDOW * 1000 / RATE
    _CONTEXT = 32

    def __init__(self) -> None:
        self._session = _session("silero_vad.onnx")
        self._rate = np.array(RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._memory = np.zeros((2, 1, 128), dtype=np.float32)
        self._input = np.zeros((1, self._CONTEXT + self.WINDOW), dtype=np.float32)
        self._waiting = np.zeros(0, dtype=np.float32)

    def push(self, pcm: np.ndarray) -> list[float]:
        """The chance (0 to 1) of speech in each 32 ms window that this audio completes."""
        waiting = np.concatenate([self._waiting, to_float(pcm)])
        chances = []
        while len(waiting) >= self.WINDOW:
            self._input[0, self._CONTEXT :] = waiting[: self.WINDOW]
            chance, self._memory = self._session.run(
                None, {"input": self._input, "state": self._memory, "sr": self._rate}
            )
            chances.append(float(chance[0, 0]))
            self._input[0, : self._CONTEXT] = waiting[self.WINDOW - self._CONTEXT : self.WINDOW]
            waiting = waiting[self.WINDOW :]
        self._waiting = waiting
        return chances


class SmartTurn:
    """How finished a turn sounds, from 0 (mid-sentence) to 1 (done).

    It listens to the melody of the voice rather than the words, so it needs no
    transcript. It was trained on turns followed by about 200 ms of quiet.

    It's so touchy that rounding can change its mind, so another kind of processor may give the
    same pause another score. That's why its scores for the callers that come with the app are
    kept next to them: those calls are the same on every computer.
    """

    SECONDS = 8
    _RATE = 16000

    def __init__(self, threads: int = 1) -> None:
        """One thread is right for replays, where many calls run side by side. A live call
        gets its answer sooner with four."""
        self._session = _session(SMART_TURN, threads)

    def score(self, turn: np.ndarray) -> float:
        """`turn` is the caller's audio so far, ending in a short stretch of quiet."""
        turn = turn[-self.SECONDS * RATE :]
        key = hashlib.blake2b(turn.tobytes(), digest_size=16).hexdigest()
        if key in kept_scores():
            return kept_scores()[key]
        if key not in new_scores:
            if len(new_scores) > 50_000:
                new_scores.clear()
            features = whisper_features(resample(turn, RATE, self._RATE), self.SECONDS)
            (output,) = self._session.run(None, {"input_features": features[None]})
            new_scores[key] = float(output.reshape(-1)[0])
        return new_scores[key]


# Trying many settings on one call asks about the same pauses again and again.
new_scores: dict[str, float] = {}


@cache
def kept_scores() -> dict[str, float]:
    """What it said about the callers that come with the app. `web/demo.py --keep` writes this."""
    if not KEPT_SCORES.exists():
        return {}
    kept = json.loads(KEPT_SCORES.read_text("utf-8"))
    return kept["scores"] if kept["model"] == SMART_TURN else {}


# ------------------------------------------------------------------ Smart Turn's input

_FFT, _HOP, _MELS = 400, 160, 80


def whisper_features(pcm: np.ndarray, seconds: int) -> np.ndarray:
    """The log-mel picture Whisper-based models take: 80 bands by 100 columns a second.

    Short audio is padded at the front, so the end of the turn is always at the end.
    """
    wanted = seconds * 16000
    audio = to_float(pcm)[-wanted:]
    audio = np.pad(audio, (wanted - len(audio), 0)).astype(np.float64)
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    audio = np.pad(audio, _FFT // 2, mode="reflect")
    columns = np.lib.stride_tricks.sliding_window_view(audio, _FFT)[::_HOP][:-1]
    power = np.abs(np.fft.rfft(columns * _hann(), axis=1)) ** 2
    log_mel = np.log10(np.maximum(power @ _mel_filters().T, 1e-10))
    log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
    return ((log_mel + 4.0) / 4.0).T.astype(np.float32)


@cache
def _hann() -> np.ndarray:
    return np.hanning(_FFT + 1)[:-1]


@cache
def _mel_filters() -> np.ndarray:
    """Slaney-style triangular filters: evenly spaced to 1 kHz, then logarithmic."""
    step, corner, slope = 200 / 3, 1000.0, np.log(6.4) / 27

    def to_mel(hz: float) -> float:
        return hz / step if hz < corner else corner / step + np.log(hz / corner) / slope

    mels = np.linspace(to_mel(0), to_mel(8000), _MELS + 2)
    edges = np.where(
        mels < corner / step, mels * step, corner * np.exp(slope * (mels - corner / step))
    )
    bins = np.linspace(0, 8000, _FFT // 2 + 1)
    rising = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    triangles = np.maximum(0, np.minimum(rising, falling))
    return triangles * (2.0 / (edges[2:] - edges[:-2]))[:, None]
