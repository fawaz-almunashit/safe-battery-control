"""The safety filter: the last step between any controller and the battery.

It limits the requested power so that the true SOC stays inside its range for
every battery that is no worse than the margins allow. `docs/theory.md` has the
proof, and `firmware/safe_battery.h` is the same filter in C.
"""

from dataclasses import dataclass

import numpy as np

from .battery import Battery


@dataclass(frozen=True)
class Margins:
    """The largest differences between the datasheet and the real battery."""

    capacity_fade: float = 0.20      # share of the capacity lost with age
    efficiency_error: float = 0.03   # in each direction, absolute
    soc_error: float = 0.03          # of the SOC reading, absolute


DATASHEET_ONLY = Margins(0.0, 0.0, 0.0)


class SafetyFilter:
    def __init__(self, battery=Battery(), margins=Margins()):
        self.battery = battery
        self.margins = margins
        capacity = battery.capacity_kwh * (1 - margins.capacity_fade)
        fastest_charge = min(1.0, battery.charge_eff + margins.efficiency_error)
        weakest_discharge = battery.discharge_eff - margins.efficiency_error
        # Power that would fill or empty the whole range in one hour, worst case.
        self._charge_gain = capacity / fastest_charge
        self._discharge_gain = capacity * weakest_discharge

    def limits(self, soc_reading, step_h):
        """Return the largest safe (charge, discharge) power in kW."""
        b, e = self.battery, self.margins.soc_error
        room = np.maximum(b.soc_max - e - soc_reading, 0.0)
        stored = np.maximum(soc_reading - e - b.soc_min, 0.0)
        charge = np.minimum(room * self._charge_gain / step_h, b.max_charge_kw)
        discharge = np.minimum(stored * self._discharge_gain / step_h, b.max_discharge_kw)
        return charge, discharge

    def apply(self, request_kw, soc_reading, step_h):
        """Return the safe power closest to the request."""
        charge, discharge = self.limits(soc_reading, step_h)
        return np.clip(request_kw, -discharge, charge)
