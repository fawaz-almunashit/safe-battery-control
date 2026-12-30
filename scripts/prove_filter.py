"""Prove the safety filter with the Z3 theorem prover.

Z3 searches for a counterexample over all real numbers, not over samples.
"unsat" means that none exists, which is a proof. Usage: python scripts/prove_filter.py
"""

import sys

from z3 import And, If, Or, Real, Solver, sat, unsat

# Datasheet values and margins, all unknown positive numbers in their valid ranges.
capacity, charge_eff, discharge_eff, low, high = (
    Real(n) for n in ("capacity", "charge_eff", "discharge_eff", "soc_min", "soc_max"))
fade, eff_error, soc_error, step, p_charge, p_discharge = (
    Real(n) for n in ("fade", "eff_error", "soc_error", "step", "max_charge", "max_discharge"))
valid_settings = And(
    capacity > 0, step > 0, p_charge >= 0, p_discharge >= 0, 0 <= low, low < high, high <= 1,
    0 <= fade, fade < 1, 0 <= soc_error, 0 <= eff_error, eff_error < discharge_eff,
    0 < charge_eff, charge_eff <= 1, discharge_eff <= 1,
)

# The real battery: any capacity, efficiency and SOC reading that the margins allow.
true_capacity, true_in, true_out, soc, reading, request = (
    Real(n) for n in ("true_capacity", "true_in", "true_out", "soc", "reading", "request"))
allowed_battery = And(
    true_capacity >= capacity * (1 - fade),
    true_in > 0, true_in <= 1, true_in <= charge_eff + eff_error,
    true_out <= 1, true_out >= discharge_eff - eff_error, true_out > 0,
    reading >= soc - soc_error, reading <= soc + soc_error,
)


def smaller(a, b):
    return If(a < b, a, b)


def larger(a, b):
    return If(a > b, a, b)


worst_capacity = capacity * (1 - fade)
room = larger(high - soc_error - reading, 0)
stored = larger(reading - soc_error - low, 0)
charge_limit = smaller(room * worst_capacity / (smaller(1, charge_eff + eff_error) * step), p_charge)
discharge_limit = smaller(stored * worst_capacity * (discharge_eff - eff_error) / step, p_discharge)
power = If(request > charge_limit, charge_limit, If(request < -discharge_limit, -discharge_limit, request))
next_soc = soc + If(
    power > 0,
    true_in * power * step / true_capacity,
    power * step / (true_out * true_capacity),
)

# The battery and margins of this project, for the claims that need one example.
EXAMPLE = And(
    capacity == 6.4, p_charge == 5, p_discharge == 5, charge_eff == 0.95, discharge_eff == 0.95,
    low == 0.1, high == 0.9, fade == 0.2, eff_error == 0.03, soc_error == 0.03, step == 1,
)

CLAIMS = {
    # name: (what must never happen, expected answer)
    "SOC never rises above its maximum": (next_soc > high, unsat),
    "SOC never falls below its minimum": (next_soc < low, unsat),
    "The filter never exceeds the power limits": (Or(power > p_charge, power < -p_discharge), unsat),
    "A safe request passes unchanged": (
        And(request <= charge_limit, request >= -discharge_limit, power != request), unsat),
}


def main():
    failed = False
    for name, (violation, expected) in CLAIMS.items():
        solver = Solver()
        solver.set("timeout", 600_000)
        solver.add(valid_settings, allowed_battery, low <= soc, soc <= high, violation)
        answer = solver.check()
        failed |= answer != expected
        print(f"{'PROVED' if answer == expected else 'FAILED'}: {name} ({answer})")

    # The margins are needed, and they are not larger than needed. In each case below,
    # Z3 finds a real battery that would leave its range, for one example battery.
    datasheet_charge = larger(high - reading, 0) * capacity / (charge_eff * step)
    datasheet_discharge = larger(reading - low, 0) * capacity * discharge_eff / step
    for name, charge, discharge in (
        ("Limits from the datasheet alone are not safe", datasheet_charge, datasheet_discharge),
        ("0.1% more charging power would not be safe", charge_limit * 1.001, 0),
        ("0.1% more discharging power would not be safe", 0, discharge_limit * 1.001),
    ):
        solver = Solver()
        solver.set("timeout", 600_000)
        solver.add(
            EXAMPLE, valid_settings, allowed_battery, low <= soc, soc <= high,
            charge < p_charge, discharge < p_discharge,
            Or(soc + true_in * charge * step / true_capacity > high,
               soc - discharge * step / (true_out * true_capacity) < low),
        )
        answer = solver.check()
        failed |= answer != sat
        print(f"{'PROVED' if answer == sat else 'FAILED'}: {name} ({answer})")
    sys.exit(failed)


if __name__ == "__main__":
    main()
