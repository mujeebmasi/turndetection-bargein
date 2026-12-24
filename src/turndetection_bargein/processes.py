"""Using the whole computer: helper processes, and asking Windows not to slow them down.

Windows runs programs without a visible window in a power-saving mode. On the laptop this
was written on, that made one Smart Turn check take 200 ms instead of 50. A live call can't
wait that long, so the app opts out, for its own process only. Other systems don't do this.
"""

import ctypes
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor


def worker_pool(count: int, **options: object) -> ProcessPoolExecutor:
    """Processes to share the work with. They start fresh on every system.

    Left to itself, Linux would copy this process, models and all, and a copied model can hang.
    """
    fresh = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(count, mp_context=fresh, initializer=full_speed, **options)


def full_speed() -> bool:
    """True if there was something to switch off, and it worked."""
    if sys.platform != "win32":
        return False

    class PowerThrottling(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_ulong),
            ("control_mask", ctypes.c_ulong),
            ("state_mask", ctypes.c_ulong),
        ]

    execution_speed = 0x1
    wanted = PowerThrottling(version=1, control_mask=execution_speed, state_mask=0)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong,
    ]  # fmt: skip
    process_power_throttling = 4
    return bool(
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            process_power_throttling,
            ctypes.byref(wanted),
            ctypes.sizeof(wanted),
        )
    )
