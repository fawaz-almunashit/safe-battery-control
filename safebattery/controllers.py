"""Four ways to decide what the battery does in the next hour.

Each controller returns a function of the hour and the SOC reading. Its answer
is a decision between -1 (supply the home) and 1 (charge from the grid), which
`home.dispatch` turns into a power request. All of them see the same facts: the
past, the published prices and the SOC reading.
"""

import numpy as np
from numba import njit, prange

from .battery import Battery
from .forecast import HORIZON, net_ahead, observe, scale_prices
from .safety import Margins


def self_consumption(homes, tariff, battery=Battery()):
    """The usual factory setting: use the battery whenever the sun is not enough."""
    return lambda t, soc: np.full(len(soc), -1.0)


def price_rule(homes, tariff, battery=Battery(), top_up_hours=3, ratio=1.3):
    """Like self-consumption, but fill the battery just before prices rise.

    A coming hour is expensive when it costs `ratio` times the current one.
    """
    expensive = tariff.ahead > ratio * tariff.price[:, None]
    wait = np.where(expensive.any(1), expensive.argmax(1), HORIZON)

    def decide(t, soc):
        if wait[t] > top_up_hours:
            return np.full(len(soc), -1.0)
        missing = np.maximum(battery.soc_max - soc, 0) * battery.capacity_kwh / battery.charge_eff
        return np.minimum(missing / wait[t] / battery.max_charge_kw, 1.0)

    return decide


@njit(cache=True)
def _plan(net, price, soc, capacity, limit, eff_in, eff_out, low, high, levels, discount):
    """Best first move for one home, by dynamic programming over SOC levels.

    The discount is close to 1. It settles ties: use energy now rather than
    later, and buy it as late as possible, because the forecast can be wrong.
    """
    step = (high - low) / (levels - 1)
    value = -price.min() * np.arange(levels) * step * capacity * eff_out
    move = np.zeros(levels)
    for k in range(len(net) - 1, -1, -1):
        most_out = min(limit, max(net[k], 0.0))
        new = np.empty(levels)
        for a in range(levels):
            best = np.inf
            for b in range(levels):
                energy = (b - a) * step * capacity
                power = energy / eff_in if energy > 0 else energy * eff_out
                if power > limit or power < -most_out - 1e-9:
                    continue
                cost = price[k] * max(net[k] + power, 0.0) + discount * value[b]
                if cost < best:
                    best = cost
                    move[a] = power
            new[a] = best
        value = new
    x = (min(max(soc, low), high) - low) / step
    a = min(int(x), levels - 2)
    return (1 - (x - a)) * move[a] + (x - a) * move[a + 1]


@njit(parallel=True, cache=True)
def _plan_all(net, price, soc, *settings):
    first = np.empty(len(soc))
    for i in prange(len(soc)):
        first[i] = _plan(net[i], price, soc[i], *settings)
    return first


def predictive(homes, tariff, battery=Battery(), margins=Margins(), levels=41, discount=0.995, memory=0.6):
    """Model predictive control: every hour, plan the next 24 hours again.

    The planner knows the margins of the safety filter. It also carries the
    last forecast error forward, fading by `memory` each hour.
    """
    ahead, error = net_ahead(homes.net, homes.hour)
    fade = memory ** np.arange(1, HORIZON + 1)
    net = ahead + error[..., None] * fade
    low, high = battery.soc_min + margins.soc_error, battery.soc_max - margins.soc_error

    def decide(t, soc):
        power = _plan_all(
            net[:, t].astype(np.float64), tariff.ahead[t].astype(np.float64), soc.astype(np.float64),
            battery.capacity_kwh, battery.max_charge_kw, battery.charge_eff, battery.discharge_eff,
            low, high, levels, discount,
        )
        from_grid = np.maximum(power, 0) > np.maximum(-net[:, t, 0], 0) + 1e-3
        return np.where(from_grid, power / battery.max_charge_kw, np.where(power < -1e-3, -1.0, 0.0))

    return decide


def neural(homes, tariff, policy, battery=Battery()):
    """The trained neural network."""
    ahead, error = net_ahead(homes.net, homes.hour)
    prices = scale_prices(tariff.ahead)
    return lambda t, soc: policy(observe(soc, error[:, t], ahead[:, t], prices[t], battery.capacity_kwh))
