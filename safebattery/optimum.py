"""The lowest possible bill, found with perfect knowledge of the whole year."""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .battery import Battery


def lowest_cost(net, price, battery=Battery(), start=0.5):
    """Solve one home as a linear program and return its bill.

    Variables for every hour: charge, discharge, grid import and SOC.
    """
    n = len(net)
    one, none = sp.identity(n, format="csr"), sp.csr_matrix((n, n))
    change = sp.diags([1.0, -1.0], [0, -1], shape=(n, n), format="csr")
    c = battery.capacity_kwh

    import_covers_need = sp.hstack([one, -one, -one, none])
    soc_balance = sp.hstack([-battery.charge_eff / c * one, one / (battery.discharge_eff * c), none, change])
    first = np.zeros(n)
    first[0] = start

    def box(low, high):
        return np.column_stack([np.broadcast_to(low, n), np.broadcast_to(high, n)])

    solution = linprog(
        np.concatenate([np.zeros(2 * n), price, np.zeros(n)]),
        A_ub=import_covers_need, b_ub=-net, A_eq=soc_balance, b_eq=first,
        bounds=np.vstack([
            box(0.0, battery.max_charge_kw),
            box(0.0, np.minimum(battery.max_discharge_kw, np.maximum(net, 0))),
            box(0.0, np.inf),
            box(battery.soc_min, battery.soc_max),
        ]),
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.fun
