"""Battery model: how much the state of charge (SOC) moves in one time step."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Battery:
    """Datasheet values. Power is measured on the AC side, SOC runs from 0 to 1."""

    capacity_kwh: float = 6.4
    max_charge_kw: float = 5.0
    max_discharge_kw: float = 5.0
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90

    def aged(self, capacity_fade=0.0, efficiency_drop=0.0):
        """Return the same battery after it has lost capacity and efficiency."""
        return replace(
            self,
            capacity_kwh=self.capacity_kwh * (1 - capacity_fade),
            charge_eff=self.charge_eff - efficiency_drop,
            discharge_eff=self.discharge_eff - efficiency_drop,
        )

    def next_soc(self, soc, power_kw, step_h):
        """SOC after one step. Positive power charges, negative power discharges.

        The result is not limited to 0..1, so a caller can see an overshoot.
        """
        charge = np.maximum(power_kw, 0.0)
        discharge = np.maximum(-np.asarray(power_kw), 0.0)
        energy = step_h * (self.charge_eff * charge - discharge / self.discharge_eff)
        return soc + energy / self.capacity_kwh
