"""One year in a home: solar, load, battery, grid and the electricity bill."""

from dataclasses import dataclass

import numpy as np

from .battery import Battery


def dispatch(action, net_kw, battery):
    """Turn a decision between -1 and 1 into a power request in kW.

    Solar surplus always goes to the battery first. Beyond that, a positive
    action charges from the grid, a negative one lets the battery supply the
    home, and zero keeps the energy for later. The battery never exports.
    """
    surplus = np.maximum(-net_kw, 0.0)
    need = np.maximum(net_kw, 0.0)
    charge = np.maximum(surplus, np.maximum(action, 0.0) * battery.max_charge_kw)
    discharge = np.minimum(need, np.maximum(-action, 0.0) * battery.max_discharge_kw)
    return np.where(surplus > 0, charge, np.where(action > 0, charge, -discharge))


def grid_import(net_kw, power_kw):
    return np.maximum(net_kw + power_kw, 0.0)


@dataclass
class Result:
    soc: np.ndarray         # true SOC after each hour, shape (homes, hours)
    power: np.ndarray       # battery power, kW
    imported: np.ndarray    # energy from the grid, kWh
    cost: np.ndarray        # bill of each home over the period

    def violations(self, battery, tolerance=1e-6):
        """Hours with the true SOC outside its range, and the largest excess."""
        over = np.maximum(self.soc - battery.soc_max, battery.soc_min - self.soc)
        return (over > tolerance), np.maximum(over, 0.0)


def bounded_noise(shape, limit, seed, memory=0.98):
    """Slowly wandering sensor error that never exceeds the limit."""
    rng = np.random.default_rng(seed)
    out, value = np.empty(shape), rng.uniform(-limit, limit, shape[0])
    for t in range(shape[1]):
        out[:, t] = value
        value = np.clip(memory * value + rng.normal(0, 0.3 * limit, shape[0]), -limit, limit)
    return out


def simulate(homes, tariff, controller, protect, battery=Battery(), actual=None, sensor_error=0.0, seed=0):
    """Run a controller on every home for the whole period.

    `battery` holds the datasheet values that the controller and the filter
    know, `actual` the real battery. `protect(request, reading, step_h)` is the
    safety filter, or None to send every request straight to the battery.
    """
    actual = actual or battery
    n, hours = homes.load.shape
    net = homes.net
    noise = bounded_noise((n, hours), sensor_error, seed) if sensor_error else np.zeros((n, hours))
    soc = np.full(n, 0.5)
    log_soc, log_power = np.empty((n, hours)), np.empty((n, hours))
    for t in range(hours):
        reading = np.clip(soc + noise[:, t], 0.0, 1.0)
        request = dispatch(controller(t, reading), net[:, t], battery)
        power = request if protect is None else protect(request, reading, 1.0)
        # Physics has the last word: a full cell cannot take more energy, an empty one gives none.
        power = np.clip(
            power,
            -np.maximum(soc, 0) * actual.capacity_kwh * actual.discharge_eff,
            np.maximum(1 - soc, 0) * actual.capacity_kwh / actual.charge_eff,
        )
        soc = actual.next_soc(soc, power, 1.0)
        log_soc[:, t], log_power[:, t] = soc, power
    imported = grid_import(net, log_power)
    return Result(log_soc, log_power, imported, imported @ tariff.price)
