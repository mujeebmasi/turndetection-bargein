"""Makes up a phone call from a single number, its seed.

The seed decides the settings, the phone line, and who says what and when. Callers pause at bad
moments, talk over the agent, cough and mumble. The network is slow and drops audio. Smart Turn
is replaced by something that answers at random. The same seed always makes the same call.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from turndetection_bargein.audio import FRAME_MS, ms_to_samples, rms
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.replays.replay import PhoneLine, Replay, replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.models import SpeechDetector
from turndetection_bargein.turn_taking.playback import SpeechPiece


class LoudnessDetector:
    """Speech is whatever is loud. For tests and stress runs, where the audio is made up."""

    def __init__(self, level: float = 500, window_ms: float = FRAME_MS) -> None:
        self.level = level
        self.WINDOW_MS = window_ms
        self._waiting = np.zeros(0, dtype=np.int16)

    def push(self, pcm: np.ndarray) -> list[float]:
        size = ms_to_samples(self.WINDOW_MS)
        waiting = np.concatenate([self._waiting, pcm])
        whole = len(waiting) // size * size
        self._waiting = waiting[whole:]
        return [float(rms(part) >= self.level) for part in waiting[:whole].reshape(-1, size)]


class RandomScorer:
    """In place of Smart Turn: a score that depends on nothing but the audio and the seed."""

    def __init__(self, seed: int) -> None:
        self.key = seed.to_bytes(8, "little")

    def score(self, audio: np.ndarray) -> float:
        digest = hashlib.blake2b(audio.tobytes(), digest_size=4, key=self.key).digest()
        return int.from_bytes(digest, "little") / 2**32


@dataclass(frozen=True)
class MadeUpCall:
    """Everything that makes one call what it is."""

    seed: int
    plan: CallPlan
    settings: Settings
    line: PhoneLine

    def run(self) -> Replay:
        # Silero judges 32 ms at a time, which never lines up with frames of 20 ms. Half of the
        # calls are heard that way.
        window_ms = SpeechDetector.WINDOW_MS if self.seed % 2 else FRAME_MS
        return replay(
            self.plan,
            self.settings,
            self.line,
            detector=LoudnessDetector(window_ms=window_ms),
            scorer=RandomScorer(self.seed),
        )


def make_call(seed: int) -> MadeUpCall:
    rng = np.random.default_rng(seed)

    def pick(low: float, high: float) -> int:
        return int(rng.integers(low / FRAME_MS, high / FRAME_MS + 1)) * FRAME_MS

    def noise(ms: float) -> np.ndarray:
        # Never silent for a frame, so every frame can be recognised.
        return rng.integers(1500, 6000, ms_to_samples(ms), dtype=np.int16) * rng.choice(
            np.array([-1, 1], dtype=np.int16), ms_to_samples(ms)
        )

    def reply() -> tuple[SpeechPiece, ...]:
        words = "one two three four five six seven eight nine ten".split()
        return tuple(
            SpeechPiece(noise(pick(200, 2500)), " ".join(words[: rng.integers(1, 10)]))
            for _ in range(rng.integers(1, 4))
        )

    def speech(bursts: int, longest: float) -> np.ndarray:
        parts = [noise(pick(120, longest))]
        for _ in range(bursts - 1):
            parts += [np.zeros(ms_to_samples(pick(60, 1800)), np.int16), noise(pick(120, longest))]
        return np.concatenate(parts)

    lines = []
    for index in range(rng.integers(1, 6)):
        kind = rng.choice(["turn", "interruption", "backchannel", "noise"], p=[0.6, 0.2, 0.1, 0.1])
        if index == 0:
            kind = "turn"
        if kind == "turn":
            audio, delay = speech(int(rng.integers(1, 5)), 1500), pick(100, 1500)
        elif kind == "interruption":
            audio, delay = speech(int(rng.integers(1, 3)), 1500), pick(100, 3000)
        else:
            audio, delay = speech(1, 500), pick(100, 3000)
        wants = kind in ("turn", "interruption")
        text = {"backchannel": "mm-hm", "noise": ""}.get(str(kind)) or str(
            rng.choice(["no, wait", "some words"])
        )
        said = reply() if wants else ()
        lines.append(CallerLine(audio, str(kind), delay_ms=delay, text=text, reply=said))

    smart = bool(rng.random() < 0.6)
    wait = pick(200, 1200)
    return MadeUpCall(
        seed,
        CallPlan(
            f"seed {seed}",
            lines,
            opening=reply() if rng.random() < 0.8 else (),
            think_ms=pick(0, 2000),
            piece_ms=pick(0, 900),
        ),
        Settings(
            wait_ms=wait,
            smart_turn=smart,
            max_wait_ms=wait + pick(0, 1500),
            head_start=bool(rng.random() < 0.6),
            interrupt_ms=pick(0, 700),
            backchannel_ms=pick(0, 1000),
        ),
        PhoneLine(
            delay_ms=pick(0, 200),
            loss=float(rng.choice([0, 0, 0.02])),
            seed=seed,
        ),
    )
