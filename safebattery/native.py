"""Builds the firmware for this computer and calls it from Python."""

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .battery import Battery
from .safety import Margins

FIRMWARE = Path(__file__).resolve().parents[1] / "firmware"
STRICT = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Wconversion", "-Wdouble-promotion", "-Werror"]


class Config(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float) for name in (
        "capacity_kwh", "max_charge_kw", "max_discharge_kw", "charge_eff", "discharge_eff",
        "soc_min", "soc_max", "capacity_fade", "efficiency_error", "soc_error")]

    @classmethod
    def of(cls, battery=Battery(), margins=Margins()):
        return cls(*vars(battery).values(), *vars(margins).values())


class StressResult(ctypes.Structure):
    _fields_ = [("steps", ctypes.c_int64), ("outside", ctypes.c_int64), ("worst", ctypes.c_double)]


@lru_cache
def library():
    target = Path(tempfile.mkdtemp()) / "firmware.so"
    subprocess.run(
        ["cc", *STRICT, "-shared", "-fPIC", str(FIRMWARE / "tests" / "native.c"), "-o", str(target), "-lm"],
        check=True,
    )
    lib = ctypes.CDLL(str(target))
    lib.stress.restype = StressResult
    lib.stress.argtypes = [ctypes.c_int64, ctypes.c_uint64, ctypes.c_int32]
    lib.run_year.restype = ctypes.c_double
    lib.filter.restype = ctypes.c_float
    lib.filter.argtypes = [ctypes.POINTER(Config)] + [ctypes.c_float] * 3
    return lib


def safe_power(request_kw, soc_reading, step_h, battery=Battery(), margins=Margins()):
    """The filter exactly as the microcontroller runs it."""
    return library().filter(ctypes.byref(Config.of(battery, margins)), request_kw, soc_reading, step_h)


def stress(steps, seed=1, mode=2):
    """Random batteries and commands. Mode 0: no protection, 1: datasheet limits, 2: safety filter."""
    return library().stress(steps, seed, mode)


def run_year(net, tariff, hour, battery=Battery(), margins=Margins()):
    """One home for a year with the complete firmware. Returns (bill, SOC after each hour)."""
    def pointer(array, kind):
        return array.ctypes.data_as(ctypes.POINTER(kind))

    net, ahead = net.astype(np.float32), np.ascontiguousarray(tariff.ahead, np.float32)
    hour, log = hour.astype(np.uint8), np.empty(len(net), np.float32)
    config = Config.of(battery, margins)
    bill = library().run_year(
        ctypes.byref(config), pointer(net, ctypes.c_float), pointer(ahead, ctypes.c_float),
        pointer(hour, ctypes.c_uint8), len(net), pointer(log, ctypes.c_float),
    )
    return bill, log
