"""Final results on the homes that no training has seen.

Usage: python scripts/evaluate.py
Writes results/savings.csv, results/safety.csv and results/summary.json.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safebattery import controllers  # noqa: E402
from safebattery.battery import Battery  # noqa: E402
from safebattery.data import TEST_HOMES, load_homes, load_tariffs  # noqa: E402
from safebattery.home import simulate  # noqa: E402
from safebattery.optimum import lowest_cost  # noqa: E402
from safebattery.policy import Policy  # noqa: E402
from safebattery.safety import DATASHEET_ONLY, Margins, SafetyFilter  # noqa: E402

BATTERY, MARGINS = Battery(), Margins()
PROTECTION = {
    "None": None,
    "Datasheet limits": SafetyFilter(BATTERY, DATASHEET_ONLY).apply,
    "Safety filter": SafetyFilter(BATTERY, MARGINS).apply,
}


def all_controllers(policy):
    return {
        "Factory setting": controllers.self_consumption,
        "Tuned price rule": controllers.price_rule,
        "24-hour planner": controllers.predictive,
        "Neural network": lambda homes, tariff, battery=BATTERY: controllers.neural(homes, tariff, policy, battery),
    }


def savings(homes, policy):
    """Yearly saving per home with a new battery and the safety filter."""
    rows = []
    for tariff in load_tariffs():
        without = np.maximum(homes.net, 0) @ tariff.price
        best = without - np.array([lowest_cost(net, tariff.price, BATTERY) for net in homes.net])

        def add(name, saved, cycles=None):
            rows.append({
                "tariff": tariff.name, "currency": tariff.currency, "controller": name,
                "bill_without_battery": round(without.mean(), 2), "saving_per_year": round(saved.mean(), 2),
                "share_of_best": round(saved.sum() / best.sum(), 4),
                "full_cycles_per_year": "" if cycles is None else round(cycles.mean()),
            })

        for name, make in all_controllers(policy).items():
            run = simulate(homes, tariff, make(homes, tariff), PROTECTION["Safety filter"], BATTERY)
            add(name, without - run.cost, np.abs(run.power).sum(1) / 2 / BATTERY.capacity_kwh)
        add("Best possible, future known", best)
    return rows


def safety(homes, policy):
    """The worst battery that the margins allow: aged, inefficient, wrong SOC reading."""
    aged = BATTERY.aged(MARGINS.capacity_fade, MARGINS.efficiency_error)
    rows = []
    for tariff in load_tariffs():
        without = np.maximum(homes.net, 0) @ tariff.price
        for name, make in all_controllers(policy).items():
            for protection, protect in PROTECTION.items():
                run = simulate(homes, tariff, make(homes, tariff), protect, BATTERY, aged, MARGINS.soc_error, seed=7)
                outside, excess = run.violations(BATTERY)
                rows.append({
                    "tariff": tariff.name, "controller": name, "protection": protection,
                    "hours": outside.size, "hours_outside": int(outside.sum()),
                    "share_outside": round(outside.mean(), 5),
                    "lowest_soc": round(max(run.soc.min(), 0), 4), "highest_soc": round(run.soc.max(), 4),
                    "saving_per_year": round((without - run.cost).mean(), 2),
                })
    return rows


def write(name, rows):
    with open(ROOT / "results" / name, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{name}")
    for row in rows:
        print("  " + " | ".join(str(v) for v in row.values()))


def main():
    homes, policy = load_homes(), Policy.load().quantized()
    test = homes.select(TEST_HOMES)
    saving_rows, safety_rows = savings(test, policy), safety(homes, policy)
    write("savings.csv", saving_rows)
    write("safety.csv", safety_rows)

    # The same test for every trained network, to show how much the random start matters.
    seeds = {}
    for file in sorted((ROOT / "models").glob("seed_*.npz")):
        network = Policy.load(file)
        for tariff in load_tariffs():
            without = np.maximum(test.net, 0) @ tariff.price
            bill = simulate(test, tariff, controllers.neural(test, tariff, network), PROTECTION["Safety filter"], BATTERY).cost
            seeds.setdefault(tariff.name, []).append(round(float((without - bill).mean()), 2))
    # What the margins cost when the battery is new.
    price_of_safety = {}
    for tariff in load_tariffs():
        make = all_controllers(policy)["Neural network"](test, tariff)
        bills = [simulate(test, tariff, make, PROTECTION[p], BATTERY).cost.mean() for p in ("Datasheet limits", "Safety filter")]
        price_of_safety[tariff.name] = round(float(bills[1] - bills[0]), 2)
    summary = {"test_homes": list(TEST_HOMES), "saving_by_seed": seeds, "price_of_safety_per_year": price_of_safety}
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nsummary.json\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
