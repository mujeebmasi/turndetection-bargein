"""Speech-to-text and voices that run on this computer, so nothing here needs an API key.

- Transcriber: NVIDIA Parakeet (110M). About 150 ms for a seven-second turn.
- Voice "kristin": Piper. About 100 ms per sentence, quick enough for a live call.
- Voices "af_bella", "am_michael"...: Kokoro. They sound better and are slower than real
  time on some computers, so they're used for recording callers, not for live calls.

They come with the `live` extra. The `setup` command downloads the models once.
"""

import hashlib
import os
import tarfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from turndetection_bargein import how_to
from turndetection_bargein.audio import RATE, resample, to_float, to_int16

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    folder: str  # the folder inside the archive
    sha256: str
    megabytes: int
    what: str


TRANSCRIBER = Model(
    "parakeet",
    f"{_RELEASES}/asr-models/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2",
    "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8",
    "17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b",
    104,
    "speech-to-text",
)
KRISTIN = Model(
    "kristin",
    f"{_RELEASES}/tts-models/vits-piper-en_US-kristin-medium-fp16.tar.bz2",
    "vits-piper-en_US-kristin-medium-fp16",
    "2b38aaeb0d81a5cfaf24254f518ca265f95803519d8139487f5d7b1a95f1b9c3",
    36,
    "the voice for live calls",
)
KOKORO = Model(
    "kokoro",
    f"{_RELEASES}/tts-models/kokoro-int8-en-v0_19.tar.bz2",
    "kokoro-int8-en-v0_19",
    "c9f0dd393615805b0bab050c340834d5e684e732aec91c0e860cd30e982c08bd",
    103,
    "voices for recording new callers",
)

KOKORO_VOICES = (
    "af", "af_bella", "af_nicole", "af_sarah", "af_sky", "am_adam", "am_michael",
    "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
)  # fmt: skip


class ModelMissing(RuntimeError):
    """A speech model isn't on this computer yet. The message says how to get it."""


def models_folder() -> Path:
    return Path(os.environ.get("TURNDETECTION_MODELS", "models"))


def installed(model: Model) -> bool:
    return (models_folder() / model.name / model.folder).is_dir()


def _path(model: Model) -> Path:
    if not installed(model):
        raise ModelMissing(f"The model for {model.what} isn't here yet. Run: {how_to('setup')}")
    return models_folder() / model.name / model.folder


def download(model: Model, progress: Callable[[int, int], None] | None = None) -> Path:
    """Fetch a model and unpack it, after checking it's exactly the expected file."""
    home = models_folder() / model.name
    home.mkdir(parents=True, exist_ok=True)
    archive = home / "download.partial"
    digest = hashlib.sha256()
    with urllib.request.urlopen(model.url, timeout=60) as reply, open(archive, "wb") as file:
        total, done = int(reply.headers.get("Content-Length", 0)), 0
        while chunk := reply.read(1 << 18):
            file.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if digest.hexdigest() != model.sha256:
        archive.unlink()
        raise RuntimeError(f"The download of {model.name} is damaged or has changed. Try again.")
    with tarfile.open(archive) as tar:
        tar.extractall(home, filter="data")
    archive.unlink()
    return home / model.folder


def _sherpa():
    try:
        import sherpa_onnx
    except ImportError:
        raise ModelMissing("Speech models need the live extra. Run: uv sync --extra live") from None
    return sherpa_onnx


class Transcriber:
    def __init__(self, threads: int = 4) -> None:
        folder = _path(TRANSCRIBER)
        self._model = _sherpa().OfflineRecognizer.from_nemo_ctc(
            model=str(folder / "model.int8.onnx"),
            tokens=str(folder / "tokens.txt"),
            num_threads=threads,
        )

    def text(self, pcm: np.ndarray) -> str:
        return self._run(pcm).text.strip()

    def words(self, pcm: np.ndarray) -> list[tuple[str, float]]:
        """Each word, and when it starts in milliseconds."""
        result = self._run(pcm)
        words: list[tuple[str, float]] = []
        for token, seconds in zip(result.tokens, result.timestamps, strict=True):
            if token.startswith(" ") or not words:
                words.append((token.strip(), seconds * 1000))
            else:
                words[-1] = (words[-1][0] + token, words[-1][1])
        return words

    def _run(self, pcm: np.ndarray):
        stream = self._model.create_stream()
        stream.accept_waveform(16000, to_float(resample(pcm, RATE, 16000)))
        self._model.decode_stream(stream)
        return stream.result


class Voice:
    def __init__(self, name: str = "kristin", speed: float = 1.0, threads: int = 4) -> None:
        if name != "kristin" and name not in KOKORO_VOICES:
            known = ", ".join(["kristin", *KOKORO_VOICES])
            raise ValueError(f"There's no voice called {name!r}. There are: {known}")
        self.name, self.speed = name, speed
        self._model = _voice_model("kristin" if name == "kristin" else "kokoro", threads)
        self._speaker = 0 if name == "kristin" else KOKORO_VOICES.index(name)

    def say(self, text: str) -> np.ndarray:
        audio = self._model.generate(text, sid=self._speaker, speed=self.speed)
        samples = np.array(audio.samples, dtype=np.float32)
        return to_int16(resample(samples, audio.sample_rate, RATE))


@cache
def _voice_model(kind: str, threads: int):
    sherpa = _sherpa()
    if kind == "kristin":
        folder = _path(KRISTIN)
        model = sherpa.OfflineTtsModelConfig(
            vits=sherpa.OfflineTtsVitsModelConfig(
                model=str(folder / "en_US-kristin-medium.onnx"),
                tokens=str(folder / "tokens.txt"),
                data_dir=str(folder / "espeak-ng-data"),
            ),
            num_threads=threads,
        )
    else:
        folder = _path(KOKORO)
        model = sherpa.OfflineTtsModelConfig(
            kokoro=sherpa.OfflineTtsKokoroModelConfig(
                model=str(folder / "model.int8.onnx"),
                voices=str(folder / "voices.bin"),
                tokens=str(folder / "tokens.txt"),
                data_dir=str(folder / "espeak-ng-data"),
            ),
            num_threads=threads,
        )
    return sherpa.OfflineTts(sherpa.OfflineTtsConfig(model=model))
