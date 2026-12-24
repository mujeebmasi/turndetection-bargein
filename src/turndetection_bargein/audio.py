"""Reading, writing and converting sound. Everything in this project is phone audio: 8,000 numbers
a second, handled in frames of 20 ms (160 numbers).
"""

import io
import subprocess
import wave
from pathlib import Path

import numpy as np
import soxr

RATE = 8000
FRAME_MS = 20
FRAME = RATE * FRAME_MS // 1000  # 160 samples

SILENCE = np.zeros(FRAME, dtype=np.int16)


def ms_to_samples(ms: float) -> int:
    return round(ms * RATE / 1000)


def samples_to_ms(samples: int) -> float:
    return samples * 1000 / RATE


def frames(pcm: np.ndarray) -> list[np.ndarray]:
    """Split audio into 20 ms frames; the last one is padded with silence."""
    if not len(pcm):
        return []
    padding = -len(pcm) % FRAME
    if padding:
        pcm = np.concatenate([pcm, np.zeros(padding, dtype=np.int16)])
    return list(pcm.reshape(-1, FRAME))


def rms(pcm: np.ndarray) -> float:
    """Loudness of a piece of audio, on the 16-bit scale (0 to 32767)."""
    if not len(pcm):
        return 0.0
    return float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))


def spoken_part(pcm: np.ndarray, level: float = 150) -> tuple[int, int]:
    """Where sound starts and stops in a clip, in samples, to the nearest 20 ms frame."""
    loud = [rms(pcm[at : at + FRAME]) > level for at in range(0, len(pcm), FRAME)]
    if not any(loud):
        return 0, 0
    last = len(loud) - loud[::-1].index(True)
    return loud.index(True) * FRAME, min(len(pcm), last * FRAME)


def to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0


def to_int16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def resample(pcm: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out or not len(pcm):
        return pcm
    return soxr.resample(pcm, rate_in, rate_out)


# ------------------------------------------------------------------ mu-law (G.711)

_BIAS = 0x84
_CLIP = 32635


def _build_encode_table() -> np.ndarray:
    """The mu-law byte for every 16-bit sample, indexed by the sample's unsigned value."""
    samples = np.arange(65536, dtype=np.uint16).view(np.int16).astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(samples), _CLIP) + _BIAS
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


def _build_decode_table() -> np.ndarray:
    codes = ~np.arange(256, dtype=np.int32) & 0xFF
    exponent = (codes >> 4) & 0x07
    magnitude = (((codes & 0x0F) << 3) + _BIAS << exponent) - _BIAS
    return np.where(codes & 0x80, -magnitude, magnitude).astype(np.int16)


_ENCODE = _build_encode_table()
_DECODE = _build_decode_table()


def mulaw_encode(pcm: np.ndarray) -> bytes:
    return _ENCODE[pcm.astype(np.int16).view(np.uint16)].tobytes()


def mulaw_decode(data: bytes) -> np.ndarray:
    return _DECODE[np.frombuffer(data, dtype=np.uint8)]


def over_the_phone(pcm: np.ndarray) -> np.ndarray:
    """What the audio sounds like after the phone network has squeezed it into mu-law."""
    return _DECODE[_ENCODE[pcm.astype(np.int16).view(np.uint16)]]


# ------------------------------------------------------------------ files


def write_wav(path: str | Path, *channels: np.ndarray, rate: int = RATE) -> None:
    """One channel makes a mono file, two make a stereo one. Short channels are padded."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        file.write(wav_bytes(*channels, rate=rate))


def wav_bytes(*channels: np.ndarray, rate: int = RATE) -> bytes:
    length = max(len(channel) for channel in channels)
    data = np.zeros((length, len(channels)), dtype=np.int16)
    for index, channel in enumerate(channels):
        data[: len(channel), index] = channel
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(len(channels))
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(data.tobytes())
    return buffer.getvalue()


class AudioError(ValueError):
    """The file can't be read as audio. The message is written for the person using the app."""


def read_audio(path: str | Path) -> list[np.ndarray]:
    """Read a recording as a list of 8 kHz channels.

    16-bit WAV files are read directly. Anything else (MP3, 24-bit WAV, OGG...) goes
    through ffmpeg, if it's installed.
    """
    path = Path(path)
    if not path.exists():
        raise AudioError(f"There's no file at {path}")
    try:
        return read_wav(path.read_bytes())
    except (wave.Error, EOFError, AudioError):
        return _read_with_ffmpeg(path)


def read_wav(data: bytes) -> list[np.ndarray]:
    with wave.open(io.BytesIO(data)) as file:
        if file.getsampwidth() != 2:
            raise AudioError("Only 16-bit WAV files can be read directly")
        channels, rate = file.getnchannels(), file.getframerate()
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    samples = samples[: len(samples) // channels * channels].reshape(-1, channels)
    return [resample(samples[:, index].copy(), rate, RATE) for index in range(channels)]


def _read_with_ffmpeg(path: Path) -> list[np.ndarray]:
    command = [
        "ffmpeg", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-i", str(path), "-ar", str(RATE), "-f", "wav", "-",
    ]  # fmt: skip
    try:
        done = subprocess.run(command, capture_output=True, timeout=120, check=False)
    except FileNotFoundError:
        raise AudioError(
            f"{path.name} isn't a 16-bit WAV file. Install ffmpeg to open other formats."
        ) from None
    if done.returncode or not done.stdout:
        reason = done.stderr.decode(errors="replace").strip().splitlines()
        raise AudioError(f"{path.name} can't be read as audio: {reason[-1] if reason else ''}")
    # ffmpeg can't write the length into a WAV it is streaming, so skip its header.
    header = done.stdout.index(b"data") + 8
    channels = int.from_bytes(done.stdout[22:24], "little")
    samples = np.frombuffer(done.stdout[header:], dtype=np.int16)
    samples = samples[: len(samples) // channels * channels].reshape(-1, channels)
    return [samples[:, index].copy() for index in range(channels)]
