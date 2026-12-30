# Safe Battery Control

[![Tests](https://github.com/fawaz-almunashit/safe-battery-control/actions/workflows/tests.yml/badge.svg)](https://github.com/fawaz-almunashit/safe-battery-control/actions/workflows/tests.yml)
[![Demo](https://github.com/fawaz-almunashit/safe-battery-control/actions/workflows/demo.yml/badge.svg)](https://fawaz-almunashit.github.io/safe-battery-control/)

A neural network decides when a home battery charges and discharges. A safety filter with a mathematical proof keeps the battery inside its limits, whatever the network asks for. The complete controller is small enough for an Arduino Uno.

**[Try it in your browser](https://fawaz-almunashit.github.io/safe-battery-control/)**: switch the filter off, wear the battery out, and see what happens over a year.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/savings-dark.png">
  <img alt="Money saved per home in one year. Time of use: factory setting $318, tuned price rule $404, 24-hour planner $390, neural network $410, best possible $447. Hourly market price: €118, €126, €136, €135, best possible €160." src="figures/savings-light.png">
</picture>

## Results

| | Result |
|---|---|
| **Money** | The network cuts the yearly bill by **26%** on a time-of-use tariff and **18%** on hourly market prices. This is 29% and 14% more saving than the usual factory setting, measured on five real homes that no training has seen. |
| **Safety** | **0 hours** outside the safe range in 1.19 million simulated hours with an aged battery and a wrong sensor. Limits taken from the datasheet fail in 61% of the same hours. |
| **Battery use** | 10 to 15% fewer charging cycles than the controller with the closest saving. |
| **Hardware** | The weights take 8.4 KB. On a simulated Arduino Uno, a decision takes 179 ms and the filter 0.14 ms. |

On the simple tariff, a well-tuned rule is almost as good as the network. [Experiments](docs/experiments.md) has every number, including the ones that are less flattering.

## How it works

```mermaid
%%{init: {"flowchart": {"rankSpacing": 32, "nodeSpacing": 32, "padding": 10}}}%%
flowchart TD
    A[Meter: load minus solar] --> F[Forecast<br>usual day, updated every hour]
    F --> N[Neural network<br>50 inputs, 7,489 parameters]
    P[Prices of the next 24 hours] --> N
    N -->|decision, once per hour| D[Power request]
    D --> S{Safety filter}
    S -->|safe power| B[(Battery)]
    B -->|charge reading| S
    B -->|charge reading| N
```

1. **Forecast.** A running average for each hour of the day predicts the next 24 hours. It needs 104 bytes of memory.
2. **Neural network.** It sees the charge level, the forecast and the published prices, and decides whether to charge from the grid, wait or supply the home. Reinforcement learning (PPO) trained it on nine homes with random tariffs, batteries and sensor errors.
3. **Safety filter.** It cuts every request to the largest power that is safe, even for the worst battery that its margins allow.

## The safety filter

A real battery is not the battery of the datasheet. It loses capacity, its efficiency drifts and its charge reading is never exact. The filter knows how large these errors can be: 20% of the capacity $`f`$, 3 points of efficiency $`\delta`$ and 3 points of the reading $`\varepsilon`$. The charging limit for a step of $`\Delta t`$ hours is:

```math
P_{\text{charge}} \le \frac{(s_{\max}-\varepsilon-\hat s)\,(1-f)\,C}{\min(1,\ \eta_c+\delta)\,\Delta t}
```

A negative result means zero, and the discharging limit has the same form. With both, the charge level can never leave its range, for any controller and any request. [The proof](docs/theory.md#2-safety-filter-and-proof) takes half a page, and the Z3 theorem prover confirms it for all real numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/safety-dark.png">
  <img alt="Six days with an aged battery and a wrong sensor. With datasheet limits, the charge level leaves the safe range every day. With the safety filter, it stays inside. Hours outside the range: no protection 68%, datasheet limits 60%, safety filter none." src="figures/safety-light.png">
</picture>

The filter is one C header without dependencies, so it also fits behind any other controller:

```c
#include "safe_battery.h"

float power_kw = sb_filter(&battery, requested_kw, soc_reading, step_h);
```

The [firmware guide](docs/firmware.md) shows how to integrate it, choose the margins and handle failures.

## What the network learned

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/two-days-dark.png">
  <img alt="Two days in a test home. The battery charges from solar surplus around noon, tops up from the grid just before the expensive hours at 16:00, and supplies the home during them." src="figures/two-days-light.png">
</picture>

No rule tells the network when to buy. It stores the solar surplus, tops up from the grid shortly before prices rise at 16:00, and supplies the home during the expensive hours.

## Run it

You need Python 3.11 or later and a C compiler.

```bash
git clone https://github.com/fawaz-almunashit/safe-battery-control.git
cd safe-battery-control
pip install -r requirements.txt

python scripts/prove_filter.py    # the proof, in a second
python scripts/evaluate.py        # all results, in about two minutes
pytest                            # the tests
```

To train the network again, install `requirements-train.txt` and run `python scripts/train.py`. Five networks take about 15 minutes on two processor cores.

## Tests

Every change runs on GitHub Actions:

- the proof of the safety filter
- a search for counterexamples with 2,000 random batteries, and 10 million random commands to the C code
- a full year of the C firmware against the Python simulation
- broken inputs: missing sensor, impossible settings, infinite requests
- energy balance, no use of future data, and no controller better than the theoretical optimum
- memory and speed on a simulated Arduino Uno

## Files

```text
safebattery/   battery, safety filter, controllers, simulation and training environment
firmware/      the controller in C, and its tests
scripts/       proof, training, evaluation and figures
docs/          theory.md (equations and proof), experiments.md, firmware.md
demo/          the browser demo, which runs the same C code
tests/  data/  models/  results/  figures/
```

## Limits

This is a simulation with hourly data and 17 homes from one city. No real battery was used, and battery wear is counted but not priced. The filter protects the charge range; cell voltage, current and temperature stay the job of the battery management system. [More on the limits](docs/experiments.md#6-limits)

## About

An independent personal project by **Fawaz Saeed Al Munashit**, 2026. It uses only public data and published methods, contains no material from my university graduation project and claims no new invention.

Questions, ideas or work: [fawaz.tt6@gmail.com](mailto:fawaz.tt6@gmail.com) · [+966 50 874 5411](tel:+966508745411) · [GitHub](https://github.com/fawaz-almunashit)

The code is under the [MIT license](LICENSE). The data comes from [CityLearn](data/README.md), also under the MIT license.
