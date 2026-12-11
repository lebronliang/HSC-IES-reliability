"""Explicit short-run fuel nominations, not a change in physical capacity.

Plants buy fuel against residual electricity demand. The allocation is
proportional to available plant capacity with a declared 10% reserve margin.
Price elasticity changes the nomination; contracts remain hard upper limits.
V14 permits paid real-time balancing above nominations within those limits.
This is a benchmark procurement rule, not an empirically fitted market model.
"""

import numpy as np

VERSION = 14
RESERVE_MARGIN = 1.10


def fuel_nominations(couplings, power_graph, reference, contracts, multipliers):
    capacity = {c["power_bus"]: max(0., float(power_graph[0][c["power_bus"]]["capacity"]))
                for c in couplings}
    total_capacity = sum(capacity.values())
    residual_generation = sum(reference["flows"]["power"].get((0, b), 0.) for b in capacity)
    utilization = min(1., RESERVE_MARGIN * residual_generation / max(total_capacity, 1e-12))
    nominations, audit = {}, {}
    for c in couplings:
        user, bus, coefficient = c["gas_user"], c["power_bus"], c["coefficient"]
        multiplier = float(multipliers.get(user, 1.))
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Fuel procurement multipliers must be positive and finite")
        unpriced = coefficient * capacity[bus] * utilization
        nomination = min(float(contracts[user]), coefficient * capacity[bus], unpriced * multiplier)
        nominations[user] = max(0., nomination)
        audit[user] = {"unpriced_fuel_nomination_1000m3": unpriced,
                       "priced_fuel_nomination_1000m3": nominations[user],
                       "fuel_procurement_multiplier": multiplier,
                       "procurement_reserve_margin": RESERVE_MARGIN,
                       "forecast_residual_generation_MWh": residual_generation}
    return nominations, audit
