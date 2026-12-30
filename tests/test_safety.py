"""The safety filter: proof, random search for counterexamples, and the C version."""

import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from safebattery import native
from safebattery.battery import Battery
from safebattery.safety import DATASHEET_ONLY, Margins, SafetyFilter

ROOT = Path(__file__).resolve().parents[1]


def number(low, high):
    return st.floats(low, high, allow_nan=False)


BATTERIES = st.builds(
    Battery, capacity_kwh=number(1, 200), max_charge_kw=number(0, 400), max_discharge_kw=number(0, 400),
    charge_eff=number(0.8, 1), discharge_eff=number(0.8, 1), soc_min=number(0, 0.4), soc_max=number(0.6, 1),
)
MARGINS = st.builds(
    Margins, capacity_fade=number(0, 0.5), efficiency_error=number(0, 0.1), soc_error=number(0, 0.1))


def test_the_proof_holds():
    result = subprocess.run([sys.executable, ROOT / "scripts" / "prove_filter.py"], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


@settings(max_examples=2000, deadline=None)
@given(
    BATTERIES, MARGINS, number(-1000, 1000), number(1 / 3600, 24),
    number(0, 1), number(0, 1), number(-1, 1), number(-1, 1), number(-1, 1),
)
def test_no_allowed_battery_leaves_its_range(battery, margins, request_kw, step_h, where, age, e_in, e_out, e_soc):
    soc = battery.soc_min + where * (battery.soc_max - battery.soc_min)
    real = Battery(
        capacity_kwh=battery.capacity_kwh * (1 - age * margins.capacity_fade),
        charge_eff=min(1, battery.charge_eff + e_in * margins.efficiency_error),
        discharge_eff=min(1, battery.discharge_eff + e_out * margins.efficiency_error),
    )
    power = SafetyFilter(battery, margins).apply(request_kw, soc + e_soc * margins.soc_error, step_h)
    after = real.next_soc(soc, power, step_h)
    assert battery.soc_min - 1e-9 <= after <= battery.soc_max + 1e-9


def test_a_safe_request_passes_unchanged():
    assert SafetyFilter().apply(1.5, 0.5, 1.0) == 1.5
    assert SafetyFilter().apply(-1.5, 0.5, 1.0) == -1.5


def test_worked_example():
    # Room: 0.90 - 0.03 - 0.80 = 0.07 of 5.12 kWh, divided by an efficiency of 0.98.
    charge, discharge = SafetyFilter().limits(0.80, 1.0)
    assert charge == pytest.approx(0.07 * 5.12 / 0.98)
    # Stored: 0.80 - 0.03 - 0.10 = 0.67 of 5.12 kWh, times an efficiency of 0.92.
    assert discharge == pytest.approx(0.67 * 5.12 * 0.92)


@pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf, -0.01, 1.01])
def test_a_broken_sensor_means_idle(reading):
    assert native.safe_power(3.0, reading, 1.0) == 0.0


@pytest.mark.parametrize("request_kw, step_h", [(math.nan, 1.0), (3.0, 0.0), (3.0, -1.0), (3.0, math.nan)])
def test_a_broken_command_means_idle(request_kw, step_h):
    assert native.safe_power(request_kw, 0.5, step_h) == 0.0


@pytest.mark.parametrize("wrong", [
    {"capacity_kwh": 0.0}, {"capacity_kwh": math.nan}, {"max_charge_kw": -5.0}, {"charge_eff": 1.2},
    {"discharge_eff": 0.0}, {"soc_min": 0.95}, {"soc_max": 1.1},
])
def test_a_wrong_configuration_means_idle(wrong):
    assert native.safe_power(3.0, 0.5, 1.0, dataclasses.replace(Battery(), **wrong)) == 0.0


def test_an_infinite_request_gets_the_largest_safe_power():
    charge, discharge = SafetyFilter().limits(0.5, 1.0)
    assert native.safe_power(math.inf, 0.5, 1.0) == pytest.approx(charge, rel=1e-4)
    assert native.safe_power(-math.inf, 0.5, 1.0) == pytest.approx(-discharge, rel=1e-4)


def test_c_and_python_agree():
    rng = np.random.default_rng(1)
    for _ in range(5000):
        request, reading, step = rng.uniform(-8, 8), rng.uniform(0, 1), rng.uniform(0.01, 1)
        python = float(SafetyFilter().apply(request, reading, step))
        # The C version keeps 0.0001 % of the capacity in reserve for rounding.
        assert native.safe_power(request, reading, step) == pytest.approx(python, abs=2e-5 / step)


def test_ten_million_random_commands():
    assert native.stress(10_000_000, seed=1, mode=2).outside == 0


def test_the_margins_are_needed():
    assert native.stress(1_000_000, seed=1, mode=1).outside > 100_000


def test_datasheet_limits_are_exact_for_a_perfect_battery():
    battery = Battery()
    power = SafetyFilter(battery, DATASHEET_ONLY).apply(99.0, 0.6, 1.0)
    assert battery.next_soc(0.6, power, 1.0) == pytest.approx(battery.soc_max)
