"""What the page can send to the server, and the limits of each value."""

from pydantic import BaseModel, Field

from turndetection_bargein.settings import Settings


class SettingsRequest(BaseModel):
    """Settings from the page. Settings itself checks their ranges."""

    wait_ms: int = 500
    smart_turn: bool = True
    max_wait_ms: int = 2000
    finished_score: float = 0.5
    head_start: bool = True
    interrupt_ms: int = 300
    backchannel_ms: int = 700

    def settings(self) -> Settings:
        return Settings(**self.model_dump())


class ReplayRequest(BaseModel):
    settings: SettingsRequest
    think_ms: float | None = Field(None, ge=0, le=10_000)
    delay_ms: float = Field(0, ge=0, le=1000)
    loss: float = Field(0, ge=0, le=0.3)
    echo: float = Field(0, ge=0, le=1)


class TuneRequest(BaseModel):
    calls: list[str] = Field(default_factory=list, max_length=500)
    head_start: bool = True
    think_ms: float | None = Field(None, ge=0, le=10_000)


class CheckRequest(TuneRequest):
    accept: float = Field(0.05, ge=0, le=1)
    settings: SettingsRequest


class ChangeRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    swap: bool = False
    their_wait_ms: float | None = Field(None, ge=0, le=10_000)


def is_local(host: str) -> bool:
    """Is this the name of this very computer?"""
    name = host if host.endswith("]") else host.rsplit(":", 1)[0]
    return name in ("localhost", "127.0.0.1", "[::1]")
