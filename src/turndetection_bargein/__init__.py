"""Turn detection and barge-in for voice agents, tested by replaying phone calls."""

import os

# This app never multiplies matrices. Without this, numpy sets memory aside for it anyway, for
# every core and in every process: 777 MB each on the laptop this was written on, not 36.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def how_to(rest: str) -> str:
    """How to run another of the app's commands, from wherever this one was started."""
    command = f"turndetection-bargein {rest}"
    return f"uv run {command}" if "UV_RUN_RECURSION_DEPTH" in os.environ else command
