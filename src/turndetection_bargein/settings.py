"""The settings that decide how an agent takes turns. These are what the app helps you choose."""

from dataclasses import asdict, dataclass, fields, replace


class SettingsError(ValueError):
    """A setting is out of range. The message is written for the person using the app."""


@dataclass(frozen=True)
class Settings:
    # --- When to answer ---
    # Quiet to wait for before answering, once the caller sounds finished. Less than 200 ms
    # can't be told apart from the gap between two words.
    wait_ms: int = 500
    # Listen to whether the caller sounds finished. Off: `wait_ms` is a plain timer.
    smart_turn: bool = True
    # Quiet to wait for when they sound like they'll carry on.
    max_wait_ms: int = 2000
    # How sure Smart Turn must be (0 to 1) that the caller has finished.
    finished_score: float = 0.5
    # Start preparing the answer during the pause, and bin it if the caller carries on.
    head_start: bool = True

    # --- When to stop talking ---
    # Caller speech, while the agent talks, that makes it go quiet.
    interrupt_ms: int = 300
    # After going quiet: a sound no longer than this was only "mm-hm", so carry on.
    # Anything longer is an interruption. 0 means every sound that stops it is one.
    backchannel_ms: int = 700

    # --- What counts as speech ---
    speech_score: float = 0.5

    def __post_init__(self) -> None:
        limits = {
            "wait_ms": (200, 10_000),
            "max_wait_ms": (200, 10_000),
            "finished_score": (0, 1),
            "interrupt_ms": (0, 10_000),
            "backchannel_ms": (0, 10_000),
            "speech_score": (0.2, 0.95),
        }
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not low <= value <= high:
                raise SettingsError(f"{name} is {value}; it has to be between {low} and {high}")
        if self.smart_turn and self.max_wait_ms < self.wait_ms:
            raise SettingsError(
                f"max_wait_ms ({self.max_wait_ms}) can't be shorter than wait_ms ({self.wait_ms})"
            )

    def but(self, **changes: object) -> "Settings":
        """The same settings with a few changed."""
        unknown = changes.keys() - {field.name for field in fields(self)}
        if unknown:
            raise SettingsError(f"There's no setting called {', '.join(sorted(unknown))}")
        return replace(self, **changes)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def describe(self) -> str:
        """The settings in one line, e.g. for a table row."""
        answer = f"wait {self.wait_ms} ms"
        if self.smart_turn and self.max_wait_ms > self.wait_ms:
            answer += f", or {self.max_wait_ms} ms if unfinished"
            if self.finished_score != 0.5:
                answer += f" (less than {self.finished_score:.0%} sure)"
        return f"{answer}; stop after {self.interrupt_ms} ms"


# What calls are compared with: the way many agents are set up.
COMMON_SETTINGS = Settings(smart_turn=False, wait_ms=500)
