"""The C firmware gives the same year as the Python simulation."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from safebattery import controllers, native
from safebattery.data import load_homes, load_tariffs
from safebattery.home import simulate
from safebattery.policy import Policy
from safebattery.safety import SafetyFilter

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("number", [0, 1], ids=["time of use", "market"])
def test_one_year_is_identical(number):
    homes, tariff = load_homes().select((9,)), load_tariffs()[number]
    python = simulate(homes, tariff, controllers.neural(homes, tariff, Policy.load().quantized()), SafetyFilter().apply)
    bill, soc = native.run_year(homes.net[0], tariff, homes.hour)
    assert bill == pytest.approx(python.cost[0], abs=0.05)
    assert soc == pytest.approx(python.soc[0], abs=2e-3)


def test_rounding_the_weights_to_8_bits_costs_nothing():
    homes, tariff = load_homes(), load_tariffs()[0]
    bills = [
        simulate(homes, tariff, controllers.neural(homes, tariff, p), SafetyFilter().apply).cost.mean()
        for p in (Policy.load(), Policy.load().quantized())
    ]
    assert bills[1] == pytest.approx(bills[0], abs=0.5)


def test_the_header_belongs_to_the_model():
    header = ROOT / "firmware" / "policy.h"
    before = header.read_text()
    subprocess.run([sys.executable, ROOT / "scripts" / "export_policy.py"], check=True, capture_output=True)
    after = header.read_text()
    header.write_text(before)
    assert before == after


def test_the_code_in_the_guide_compiles(tmp_path):
    blocks = re.findall(r"```c\n(.*?)```", (ROOT / "docs" / "firmware.md").read_text(), re.DOTALL)
    assert len(blocks) == 2
    source = tmp_path / "guide.c"
    source.write_text("\n".join(blocks))
    subprocess.run(["cc", *native.STRICT, f"-I{ROOT / 'firmware'}", "-c", str(source), "-o", str(tmp_path / "guide.o")],
                   check=True)


def test_it_also_compiles_as_cpp(tmp_path):
    source = tmp_path / "main.cpp"
    source.write_text('#include "controller.h"\nstatic hb_home home;\nint main() { hb_learn(&home, 0, 1.0f); return 0; }\n')
    subprocess.run(["c++", "-std=c++11", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'firmware'}", str(source),
                    "-o", str(tmp_path / "main")], check=True)
