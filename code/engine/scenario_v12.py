"""Explicit synthetic assumptions; never fitted to MAPPO validation outcomes."""

import json
import numpy as np


def load_assumptions(case):
    path = case["data_dir"] / "scenario_assumptions_v12.json"
    if not path.exists():
        case["scenario_v12"] = {}
        return case
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("provenance") != "synthetic_mechanism_benchmark_not_observed":
        raise ValueError("Scenario assumptions must explicitly identify synthetic provenance")
    for key in ("monthly_gas_source_factor", "monthly_renewable_capacity_factor"):
        values = np.asarray(config[key], dtype=float)
        if values.shape != (12,) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Expected 12 positive scenario factors: {key}")
    for key in ("monthly_thermal_capacity_factor", "monthly_gas_transport_factor"):
        values = np.asarray(config.get(key, [1.]*12), dtype=float)
        if values.shape != (12,) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Expected 12 positive scenario factors: {key}")
    if not np.isfinite(config["thermal_capacity_factor"]) or config["thermal_capacity_factor"] <= 0:
        raise ValueError("Invalid thermal capacity factor")
    case["scenario_v12"] = config
    power, gas = case["power_network"].copy(), case["gas_network"].copy()
    power["capacity"] = power.capacity.astype(float)
    gas["capacity"] = gas.capacity.astype(float)
    plants = {c["power_bus"] for c in case["gas_to_power_couplings"]}
    power.loc[power.start.eq(0) & power.end.isin(plants), "capacity"] *= config["thermal_capacity_factor"]
    for edge in config["local_pipe_capacity_factors"]:
        mask = gas.start.eq(edge["from"]) & gas.end.eq(edge["to"])
        if mask.sum() != 1:
            raise ValueError(f"Scenario pipe not uniquely defined: {edge}")
        gas.loc[mask, "capacity"] *= edge["factor"]
    case["power_network"], case["gas_network"] = power, gas
    return case


def monthly_capacity_inputs(case, gas_network, power_network, month):
    """Apply monthly availability before component degradation and hourly weather."""
    config = case.get("scenario_v12", {})
    if not config:
        return gas_network, power_network
    gas_network = gas_network.copy()
    power_network = power_network.copy()
    gas_network.loc[gas_network.start.eq(0), "capacity"] *= config["monthly_gas_source_factor"][month-1]
    renewable_mask = power_network.start.eq(0) & power_network.end.isin(case["renewable_nodes"])
    power_network.loc[renewable_mask, "capacity"] *= config["monthly_renewable_capacity_factor"][month-1]
    plants = {c["power_bus"] for c in case["gas_to_power_couplings"]}
    power_network.loc[power_network.start.eq(0) & power_network.end.isin(plants), "capacity"] *= config.get("monthly_thermal_capacity_factor", [1.]*12)[month-1]
    from stage1_evidence_bn_learning import infer_sink_node
    sink = infer_sink_node(gas_network, sorted(case["gas_demands"]))
    gas_network.loc[gas_network.start.ne(0) & gas_network.end.ne(sink), "capacity"] *= config.get("monthly_gas_transport_factor", [1.]*12)[month-1]
    override = case.get("capacity_benchmark")
    if override:
        # These are hourly rates, applied AFTER monthly-to-hourly conversion,
        # and BEFORE component outages/derating and renewable availability.
        thermal = power_network.start.eq(0) & power_network.end.isin(plants)
        power_network.loc[thermal, "capacity"] = override["generator_rating_MW"]
        psink = infer_sink_node(power_network, sorted(case["power_demands"]))
        plen = next(c for c in power_network if str(c).startswith('length'))
        glen = next(c for c in gas_network if str(c).startswith('length'))
        pmask = power_network.start.ne(0) & power_network.end.ne(psink) & power_network[plen].gt(0)
        gmask = gas_network.start.ne(0) & gas_network.end.ne(sink) & gas_network[glen].gt(0)
        power_network.loc[pmask, "capacity"] = np.maximum(
            power_network.loc[pmask, "capacity"], override["power_line_rate_MW"])
        gas_network.loc[gmask, "capacity"] = np.maximum(
            gas_network.loc[gmask, "capacity"], override["gas_pipe_rate_1000m3_per_h"])
    return gas_network, power_network


def hourly_inputs(case, gas_network, power_network, gas_demand, power_demand, month, hour):
    config = case.get("scenario_v12", {})
    if not config:
        return gas_network, power_network, gas_demand, power_demand
    gas_network, power_network = monthly_capacity_inputs(case, gas_network, power_network, month)
    shape = np.asarray(config["hourly_power_load_shape"], dtype=float)
    if shape.shape != (24,) or not np.isfinite(shape).all() or (shape <= 0).any():
        raise ValueError("Expected 24 positive load shape entries")
    # Preserve each monthly energy total while exposing chronological surplus/deficit.
    factor = float(shape[hour]/shape.mean())
    return gas_network, power_network, gas_demand, {u: v*factor for u,v in power_demand.items()}


def wind_chronology(case, month, hour):
    config = case.get("scenario_v12", {})
    if not config or month not in config["wind_event_months"]:
        return 1.
    shape = np.asarray(config["hourly_wind_shape"], dtype=float)
    if shape.shape != (24,) or not np.isfinite(shape).all() or (shape <= 0).any():
        raise ValueError("Expected 24 positive synthetic wind multipliers")
    return float(shape[hour]/shape.mean())


def supply_tolerance(demand):
    """Energy-unit tolerance used consistently by dispatch and diagnostics."""
    return max(1e-4, 1e-7 * float(demand))
