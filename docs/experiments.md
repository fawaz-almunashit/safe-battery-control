# Experiments

1. [Setup](#1-setup)
2. [Money saved and safety in the simulation](#2-money-saved-and-safety-in-the-simulation)
3. [Stress test of the C code](#3-stress-test-of-the-c-code)
4. [Does the firmware match the simulation?](#4-does-the-firmware-match-the-simulation)
5. [What was tried](#5-what-was-tried)
6. [Limits](#6-limits)

## 1. Setup

**Homes.** One year of hourly data from 17 real homes in Fontana, California. Every third home (3, 6, 9, 12, 15) is kept for the final results. Homes 2, 8 and 14 choose between the five trained networks, and the other nine are for training.

**Tariffs.** A time-of-use tariff from California, and hourly market prices of 2024 from Spain and Portugal plus a fixed grid fee of 0.07 EUR per kWh. The network was trained on neither of them: it learned from made-up tariffs and from market prices of 2023.

**Battery.** 6.4 kWh, 5 kW, 95% efficiency in each direction, allowed range 10% to 90%. Exported solar energy earns nothing.

**Controllers.** All of them see the same facts and use the same safety filter. The settings of the rule and the planner were tuned on the training homes. [Theory](theory.md#6-controllers-used-for-comparison) describes them.

## 2. Money saved and safety in the simulation

### Money saved per home and year

New battery, safety filter on, mean of the five test homes. "Best" is the share of the saving that a perfect forecast of the whole year would allow. "Cycles" counts full charges and discharges per year.

| Controller | Time of use | Best | Cycles | Market price | Best | Cycles |
|---|---|---|---|---|---|---|
| Factory setting | $318 | 71% | 136 | €118 | 74% | 136 |
| Tuned price rule | $404 | 90% | 251 | €126 | 79% | 225 |
| 24-hour planner | $390 | 87% | 180 | €136 | 85% | 224 |
| **Neural network** | **$410** | **92%** | **225** | **€135** | **85%** | **190** |
| Future known | $447 | 100% | | €160 | 100% | |

Without a battery, the bill is $1,550 or €742.

- The network cuts the bill by 26% and 18%. That is 29% and 14% more saving than the factory setting.
- It is the best controller on one tariff and within 0.5% of the best on the other. The rule and the planner each fall behind on one of them.
- It uses the battery less than its closest rival: 10% fewer cycles than the rule on the first tariff, and 15% fewer than the planner on the second.
- On the simple tariff, a well-tuned rule is almost as good (1.3% behind). The network pays off when prices change every hour, or when one controller must fit many homes and tariffs.

### Each test home

| Home | Bill without battery | Factory setting | Price rule | Planner | Network |
|---|---|---|---|---|---|
| 3 | $1,316 | $495 | $549 | $529 | $545 |
| 6 | $2,230 | $476 | $620 | $594 | $623 |
| 9 | $1,638 | $571 | $640 | $625 | $639 |
| 12 | $993 | $48 | $53 | $65 | $77 |
| 15 | $1,572 | $2 | $158 | $137 | $163 |

| Home | Bill without battery | Factory setting | Price rule | Planner | Network |
|---|---|---|---|---|---|
| 3 | €658 | €197 | €198 | €204 | €208 |
| 6 | €1,133 | €165 | €184 | €200 | €202 |
| 9 | €756 | €204 | €211 | €221 | €220 |
| 12 | €458 | €24 | €22 | €31 | €29 |
| 15 | €705 | €1 | €13 | €25 | €19 |

Home 15 has almost no solar output, so the factory setting leaves its battery idle. The network still saves money there by buying at cheap hours.

### Five random starts

The same training was repeated from five random starts. On the test homes, the networks save $407 to $412 and €133 to €135, so the result does not depend on luck. The network used here was chosen on the validation homes, before the test.

### The worst battery that the margins allow

All 17 homes for a year, two tariffs, four controllers: 1.19 million simulated hours for each kind of protection. The battery has lost 20% of its capacity and 3 points of efficiency, and the sensor drifts between −3 and +3 points. The controllers do not know any of this.

| Hours outside 10% to 90% | No protection | Datasheet limits | Safety filter |
|---|---|---|---|
| Factory setting | 77% | 68% | **0** |
| Tuned price rule | 69% | 61% | **0** |
| 24-hour planner | 59% | 54% | **0** |
| Neural network | 68% | 60% | **0** |

Without the margins, the battery falls to 0% and reaches 100%. "Datasheet limits" means the same formula with all margins set to zero. A home battery spends most nights at the bottom of its range, which is why a small error there costs so many hours.

### The price of safety

The margins leave some energy unused. With a new battery and an exact sensor, that costs $24 or €9 per year, about 6% of the saving.

Raw numbers: [`results/`](../results)

## 3. Stress test of the C code

The [test](../firmware/tests/native.c) draws a new random battery every 1,000 steps: 1 to 200 kWh, enough power to fill it in 20 minutes to 10 hours, up to 40% capacity loss, up to 10 points of efficiency error, up to 8 points of sensor error, and steps from one second to one hour. Half of the errors are exactly at an end of their allowed range. Commands are random and up to three times too strong.

| Protection | Random commands | Outside the range |
|---|---|---|
| None, only the power limits | 20 million | 57% |
| Datasheet limits | 20 million | 40% |
| Safety filter | 200 million | **0** |

## 4. Does the firmware match the simulation?

- **Same decisions.** Over a full year in all 17 homes and with both tariffs, the bill of the C code differs from the Python simulation by less than 0.002 USD or EUR.
- **8-bit weights cost nothing.** They shrink the network from 30 KB to 8.4 KB and change the mean bill by $0.03 per year.
- **It fits on an Arduino Uno.** See the [firmware guide](firmware.md#memory-and-speed-on-an-arduino-uno).

## 5. What was tried

Mean yearly saving on the nine training homes. The best possible is $673 and €240.

| Change | Time of use | Market price |
|---|---|---|
| **Final settings: 64 units per layer, discount 0.99** | **$613** | **€208** |
| 32 units per layer | $610 | €206 |
| Discount 0.98 | $612 | €206 |
| Discount 0.995 | $612 | €207 |

The first price rule charged the battery at any cheap hour and saved $558. The improved rule saves $615, and the factory setting $513. A comparison with the weak rule would have made the network look much better than it is, so the rule was improved before the final test.

## 6. Limits

- **Simulation only.** No real battery or inverter was used.
- **Hourly data.** Within an hour, load and solar are averages. Real homes switch faster, which lowers the savings of every controller.
- **Five test homes in one climate.** Homes elsewhere can behave differently.
- **Two sources.** The market prices are from another country and other years than the homes, so prices and weather are not linked.
- **No battery wear in the bill.** Cycles are reported but not priced.
- **No payment for exported energy.** With a feed-in tariff, the results and the best strategy change.
