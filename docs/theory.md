# Theory

The equations behind each part of the project, and the proof of the safety filter.

1. [Battery model](#1-battery-model)
2. [Safety filter and proof](#2-safety-filter-and-proof)
3. [Home and electricity bill](#3-home-and-electricity-bill)
4. [Forecast](#4-forecast)
5. [Reinforcement learning](#5-reinforcement-learning)
6. [Controllers used for comparison](#6-controllers-used-for-comparison)
7. [Best possible bill](#7-best-possible-bill)
8. [References](#references)

## 1. Battery model

Power $`P`$ is measured on the AC side, and positive power charges. The state of charge (SOC) $`s`$ runs from 0 to 1. After a step of $`\Delta t`$ hours:

```math
s_{t+1} = s_t + \frac{\Delta t}{C}\left(\eta_c\,P_t^{+} - \frac{P_t^{-}}{\eta_d}\right),
\qquad P^{+} = \max(P, 0), \quad P^{-} = \max(-P, 0)
```

| Symbol | Meaning | Value here |
|---|---|---|
| $`C`$ | capacity | 6.4 kWh |
| $`\bar P_c,\ \bar P_d`$ | charging and discharging power limits | 5 kW each |
| $`\eta_c,\ \eta_d`$ | charging and discharging efficiency | 0.95 each |
| $`s_{\min},\ s_{\max}`$ | allowed SOC range | 10% and 90% |

Code: [`safebattery/battery.py`](../safebattery/battery.py)

## 2. Safety filter and proof

### What can go wrong

A controller knows the datasheet and a sensor reading $`\hat s`$. The real battery is different: it loses capacity with age, its efficiency drifts, and the reading is never exact. A command that is safe on paper can then push the real battery out of its range.

The filter is told how large these differences may be:

| Margin | Meaning | Value here |
|---|---|---|
| $`f`$ | largest loss of capacity | 20% |
| $`\delta`$ | largest efficiency error, in each direction | 0.03 |
| $`\varepsilon`$ | largest error of the SOC reading | 0.03 |

The real values (with a prime) are unknown, but they satisfy:

```math
C' \ge (1-f)\,C, \qquad
\eta_c' \le \min(1,\ \eta_c+\delta), \qquad
\eta_d' \ge \eta_d-\delta, \qquad
|\hat s - s| \le \varepsilon
```

### The filter

It computes the largest safe power in each direction:

```math
L_c = \min\left(\bar P_c,\ \frac{\max(0,\ s_{\max}-\varepsilon-\hat s)\,(1-f)\,C}{\min(1,\ \eta_c+\delta)\,\Delta t}\right)
```

```math
L_d = \min\left(\bar P_d,\ \frac{\max(0,\ \hat s-\varepsilon-s_{\min})\,(1-f)\,C\,(\eta_d-\delta)}{\Delta t}\right)
```

and returns the safe power that is closest to the request:

```math
P = \min\bigl(\max(P_{\text{request}},\ -L_d),\ L_c\bigr)
```

### Theorem

If $`s_{\min} \le s_t \le s_{\max}`$ and the real battery is within the margins, then $`s_{\min} \le s_{t+1} \le s_{\max}`$ for **every** request.

**Proof.** *Charging, $`0 \le P \le L_c`$.* The SOC does not fall, so it stays above $`s_{\min}`$. For the upper limit:

```math
s_{t+1} = s_t + \frac{\eta_c'\,P\,\Delta t}{C'}
\ \le\ s_t + \frac{\min(1,\eta_c+\delta)\,L_c\,\Delta t}{(1-f)\,C}
\ \le\ s_t + \max(0,\ s_{\max}-\varepsilon-\hat s)
```

The reading is at least $`s_t-\varepsilon`$, so $`s_{\max}-\varepsilon-\hat s \le s_{\max}-s_t`$. The right side is not negative, so the last term above is at most $`s_{\max}-s_t`$, and therefore $`s_{t+1} \le s_{\max}`$.

*Discharging, $`-L_d \le P < 0`$.* The SOC does not rise, so it stays below $`s_{\max}`$. For the lower limit:

```math
s_{t+1} = s_t - \frac{P^{-}\,\Delta t}{\eta_d'\,C'}
\ \ge\ s_t - \frac{L_d\,\Delta t}{(\eta_d-\delta)(1-f)\,C}
\ \ge\ s_t - \max(0,\ \hat s-\varepsilon-s_{\min})
\ \ge\ s_{\min}
```

The last step uses $`\hat s \le s_t+\varepsilon`$ in the same way. By induction, a battery that starts inside the range never leaves it. ∎

In control theory, this makes the SOC range a *robustly positively invariant set* (Blanchini, 1999).

### What follows from the proof

- **Any controller is safe behind the filter.** The proof never uses where the request comes from. A neural network, a rule, a bug or an attacker all give a safe power.
- **The range also holds inside the step.** With constant power, the SOC moves in one direction, so it is between its two end values at every moment.
- **Less is always safe.** If the inverter delivers less than the command, or the next command comes early, the SOC moves less. `step_h` must be the longest time until the next command.
- **The limits cannot be larger.** Take a battery exactly at the margins: $`C'=(1-f)C`$, $`\eta_c'=\min(1,\eta_c+\delta)`$ and $`\hat s=s-\varepsilon`$. Charging it with the full energy limit ends exactly at $`s_{\max}`$, so any higher limit would break the rule for this battery.

### Checked by a theorem prover

[`scripts/prove_filter.py`](../scripts/prove_filter.py) gives the same statement to the Z3 theorem prover, with all 17 quantities as unknown real numbers: any battery, any margins, any reading and any request. Z3 searches for a counterexample and reports that none exists:

```text
PROVED: SOC never rises above its maximum (unsat)
PROVED: SOC never falls below its minimum (unsat)
PROVED: The filter never exceeds the power limits (unsat)
PROVED: A safe request passes unchanged (unsat)
PROVED: Limits from the datasheet alone are not safe (sat)
PROVED: 0.1% more charging power would not be safe (sat)
PROVED: 0.1% more discharging power would not be safe (sat)
```

"unsat" means that no counterexample exists. "sat" means that Z3 found a battery that would leave its range.

### From real numbers to 32-bit floats

The proof is about real numbers, and a microcontroller rounds. [`firmware/safe_battery.h`](../firmware/safe_battery.h) therefore keeps 0.0001% of the capacity in reserve. The [stress test](experiments.md#3-stress-test-of-the-c-code) runs the C code itself with random batteries and commands.

### What the filter does not cover

It protects the SOC range. Cell voltage, current and temperature stay the job of the battery management system. The guarantee also ends where the margins end: a battery that has lost more than the share $`f`$ of its capacity can leave the range.

Code: [`safebattery/safety.py`](../safebattery/safety.py)

## 3. Home and electricity bill

The net load $`n_t`$ is the load minus the solar output in one hour. The grid supplies the rest, and the bill is the sum over the year:

```math
g_t = \max(0,\ n_t + P_t), \qquad \text{bill} = \sum_t p_t\, g_t
```

Exported energy earns nothing here, so the battery never exports. A controller decides $`a_t \in [-1, 1]`$ once per hour, which becomes a power request:

```math
P_{\text{request}} =
\begin{cases}
\max(-n_t,\ a_t^{+}\,\bar P_c) & n_t < 0 \quad \text{solar surplus always charges first} \\
a_t\,\bar P_c & n_t \ge 0,\ a_t > 0 \quad \text{charge from the grid} \\
-\min(n_t,\ -a_t\,\bar P_d) & n_t \ge 0,\ a_t \le 0 \quad \text{supply the home}
\end{cases}
```

Code: [`safebattery/home.py`](../safebattery/home.py)

## 4. Forecast

For each hour of the day $`h`$, the controller keeps a running average $`u_h`$ of the net load. After each hour it learns from the error:

```math
e_t = n_t - u_h, \qquad u_h \leftarrow u_h + 0.15\,e_t
```

The forecast for $`k`$ hours ahead is $`u_{(h+k) \bmod 24}`$. This is simple on purpose: the whole memory is 104 bytes.

The network receives 50 numbers, all limited to ±2:

| Inputs | Meaning |
|---|---|
| 1 | SOC reading |
| 1 | last forecast error, divided by $`C`$ |
| 24 | forecast of the net load for the next 24 hours, divided by $`C`$ |
| 24 | prices of the next 24 hours, relative to their mean |

Dividing the prices by their mean removes the currency. Market prices of the next day are known only from 13:00, after the daily auction. Before that, an unknown hour gets the price of the same hour one day earlier.

Code: [`safebattery/forecast.py`](../safebattery/forecast.py), [`safebattery/data.py`](../safebattery/data.py)

## 5. Reinforcement learning

**Reward.** The money saved in this hour compared with having no battery, plus the change of the stored energy at the mean price. Prices are divided by their mean:

```math
r_t = p_t\,(n_t^{+} - g_t) + \gamma\,C' s_{t+1} - C' s_t
```

The last two terms are potential-based reward shaping. They speed up learning and do not change which policy is best (Ng, Harada and Russell, 1999).

**One network for every home and tariff.** Each training environment draws at random:

- one of nine homes, with its load scaled by 0.7 to 1.3 and its solar output by 0 to 1.4
- a tariff: half are made-up time-of-use tariffs, half are market prices of 2023 with a random grid fee
- a battery that has lost 0 to 20% of its capacity and 0 to 3 points of efficiency
- an SOC sensor that is wrong by up to 3 points

The safety filter is part of the environment, so the network learns to work within its limits. Safety itself does not depend on what the network has learned.

**Algorithm.** Proximal policy optimization (PPO) from Stable-Baselines3 maximizes:

```math
\mathbb{E}_t\left[\min\bigl(\rho_t\,\hat A_t,\ \operatorname{clip}(\rho_t,\ 1-\epsilon,\ 1+\epsilon)\,\hat A_t\bigr)\right],
\qquad \rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\text{old}}(a_t \mid o_t)}
```

| Setting | Value |
|---|---|
| Policy network | 50 – 64 – 64 – 1 with tanh, 7,489 parameters |
| Value network (training only) | 50 – 128 – 128 – 1 |
| Discount $`\gamma`$, GAE $`\lambda`$, clip $`\epsilon`$ | 0.99, 0.95, 0.2 |
| Homes at once × hours per update | 64 × 256 |
| Batch size, epochs | 2,048, 6 |
| Learning rate | 0.0007, falling linearly to 0.00001 |
| Length of an episode | 14 days, with the value estimate continued at its end |
| Training | 8 million simulated hours for each of five random starts |

Code: [`safebattery/training.py`](../safebattery/training.py), [`scripts/train.py`](../scripts/train.py)

## 6. Controllers used for comparison

All controllers see the same facts and use the same safety filter.

**Factory setting.** Use the battery whenever the sun is not enough. Prices are ignored.

**Tuned price rule.** Like the factory setting, but if the price will rise to at least 1.3 times the current one within 3 hours, spread grid charging evenly over the hours until then. Both numbers were tuned on the training homes.

**24-hour planner** (model predictive control). Every hour, dynamic programming finds the cheapest plan for the next 24 hours on 41 SOC levels, and only its first step is used:

```math
V_k(s) = \min_{P}\ \bigl[\,p_k \max(0,\ \hat n_k + P) + 0.995\,V_{k+1}(s')\,\bigr],
\qquad V_{24}(s) = -p_{\min}\,\eta_d\,C\,(s - s_{\text{low}})
```

The factor 0.995 settles ties: use energy now rather than later, because the forecast $`\hat n`$ can be wrong. The planner knows the margins of the filter, and it carries the last forecast error forward, fading by 0.6 per hour.

Code: [`safebattery/controllers.py`](../safebattery/controllers.py)

## 7. Best possible bill

A linear program that knows the whole year in advance gives a bill that no controller can beat. For each home, it has four variables per hour (charging $`c_t`$, discharging $`d_t`$, grid import $`g_t`$ and SOC $`s_t`$):

```math
\begin{aligned}
\min \quad & \textstyle\sum_t p_t\,g_t \\
\text{subject to} \quad & g_t \ge n_t + c_t - d_t, \qquad g_t \ge 0 \\
& s_t = s_{t-1} + \bigl(\eta_c\,c_t - d_t/\eta_d\bigr)/C \\
& 0 \le c_t \le \bar P_c, \qquad 0 \le d_t \le \min(\bar P_d,\ n_t^{+}), \qquad s_{\min} \le s_t \le s_{\max}
\end{aligned}
```

Code: [`safebattery/optimum.py`](../safebattery/optimum.py)

## References

- F. Blanchini, "Set invariance in control," *Automatica*, 35(11), 1747–1767, 1999.
- M. Alshiekh et al., "Safe reinforcement learning via shielding," *AAAI Conference on Artificial Intelligence*, 2018.
- K. P. Wabersich et al., "Data-driven safety filters: Hamilton-Jacobi reachability, control barrier functions, and predictive methods for uncertain systems," *IEEE Control Systems Magazine*, 43(5), 137–177, 2023.
- J. Schulman et al., "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
- A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations," *ICML*, 1999.
- K. Nweye et al., "The CityLearn Challenge 2022," *Proceedings of Machine Learning Research*, 220, 85–103, 2023.
