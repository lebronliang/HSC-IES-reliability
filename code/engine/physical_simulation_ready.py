"""Independent multi-day episodes with chronological Markov/weather/SOC states.

Monthly network capacities and loads are interpreted as monthly energy/volume.
Hourly weather below is synthetic, calibrated to the supplied monthly factors.
"""

import calendar
import time

import networkx as nx
import numpy as np
import pandas as pd

from coupled_dispatch import solve_dispatch, dispatch_with_storage, fuel_deliverability

PHYSICAL_VERSION = 20
BLOCK_HOURS = 24


def renewable_support_needed(available, demand):
    from scenario_v12 import supply_tolerance
    return float(available) < float(demand)-supply_tolerance(float(demand))


def generation_fuel_limit(contract, coefficient, capacity, mode):
    if (not np.isfinite([contract,coefficient,capacity]).all()
            or min(contract,capacity)<0 or coefficient<=0):
        raise ValueError("Invalid generation fuel limit")
    physical=coefficient*capacity
    if mode=="plant_capacity":return physical
    if mode=="contract_and_plant":return min(contract,physical)
    raise ValueError("Unknown fuel delivery limit mode")


def simulate_physical(case, n_samples, seed, fixed_month=None, progress_label=None):
    import stage1_evidence_bn_learning as stage
    rng = np.random.default_rng(seed)
    from experiment_v14 import episode_hours
    block_hours = episode_hours(case)
    balancing_fraction = case.get("fuel_balancing_contract_fraction")
    if balancing_fraction is not None and (not np.isfinite(balancing_fraction) or not 0 <= balancing_fraction <= 1):
        raise ValueError("Fuel balancing contract fraction must lie in [0, 1]")
    gas_users, power_users = sorted(case["gas_demands"]), sorted(case["power_demands"])
    gs, ps = stage.infer_sink_node(case["gas_network"], gas_users), stage.infer_sink_node(case["power_network"], power_users)
    compressors = {n: stage.MarkovComponent(f"CMP_{n}", "compressor", n, stage.DEFAULT_COMPRESSOR_TRANSITION)
                   for n in case["compressor_nodes"]}
    generators = {n: stage.MarkovComponent(f"GEN_{n}", "generator", n, stage.DEFAULT_GENERATOR_TRANSITION)
                  for n in case["generator_nodes"]}
    configs = case.get("storage_configs", {})
    rows, details = [], []
    epoch = time.time()
    for i in range(n_samples):
        episode_hour = i % block_hours
        hour = episode_hour % 24
        block = i // block_hours
        if episode_hour == 0:
            month = int(fixed_month) if fixed_month else block % 12 + 1
            month_hours = calendar.monthrange(2025, month)[1] * 24
            soc = {int(n): c["min_soc_ratio"] * c["energy_capacity_MWh"] for n, c in configs.items()}
            wind_noise = rng.normal()
            for component in [*compressors.values(), *generators.values()]:
                component.sample_stationary(rng)
            forced=case.get("sampling_proposal",{}).get("forced")
            if forced and forced["node"].startswith(("CMP_","GEN_")):
                prefix,node=forced["node"].split("_")
                component=(compressors if prefix=="CMP" else generators)[int(node)]
                component.state_index=stage.STATE_NAMES.index(forced["state"])
        else:
            for component in [*compressors.values(), *generators.values()]:
                component.step(rng)
        gas_failed = [n for n in case.get("gas_failure_nodes", []) if rng.random() < case.get("exogenous_node_failure_probability", .005)]
        power_failed = [n for n in case.get("power_failure_nodes", []) if rng.random() < case.get("exogenous_node_failure_probability", .005)]
        if episode_hour==0 and forced and forced["node"].startswith(("GNODE_","PBUS_")):
            prefix,node=forced["node"].split("_")
            failed=gas_failed if prefix=="GNODE" else power_failed
            if int(node) not in failed:failed.append(int(node))
        base = stage.monthly_renewable_scalers(case["renewable_profiles"], case["renewable_nodes"], month)
        wind_noise = .85 * wind_noise + np.sqrt(1-.85**2) * rng.normal()
        sunlight = np.maximum(0., np.sin(np.pi * (np.arange(24)-6) / 12))
        sunlight /= sunlight.mean()
        cloud = float(np.clip(rng.normal(1., .12), .4, 1.3))
        scalers = {n: float(np.clip(cf * (sunlight[hour] * cloud if case["renewable_nodes"][n] == "solar"
                                        else (1. + .25 * wind_noise) * __import__("scenario_v12").wind_chronology(case, month, hour)), 0., 1.)) for n, cf in base.items()}
        gas_network, power_network = case["gas_network"].copy(), case["power_network"].copy()
        gas_network["capacity"] /= month_hours
        power_network["capacity"] /= month_hours
        gd = {u: case["gas_demands"][u][month]/month_hours for u in gas_users}
        pdemand = {u: case["power_demands"][u][month]/month_hours for u in power_users}
        from scenario_v12 import hourly_inputs
        gas_network, power_network, gd, pdemand = hourly_inputs(case, gas_network, power_network, gd, pdemand, month, hour)
        gg = stage.build_networkx_graph(gas_network, compressors, "gas_compressor", failed_nodes=gas_failed,
                     failed_node_capacity_factor=case.get("exogenous_node_failure_capacity_factor", .4))
        pg = stage.build_networkx_graph(power_network, generators, "power_generator", source_capacity_scalers=scalers,
                     failed_nodes=power_failed, failed_node_capacity_factor=case.get("exogenous_node_failure_capacity_factor", .4))
        for node in configs:
            pg.add_edge(0, int(node), capacity=0.)
        gp = {u: case.get("gas_service_priorities", {}).get(u, {}).get(month, 1.) for u in gas_users}
        pp = {u: case.get("power_service_priorities", {}).get(u, {}).get(month, 1.) for u in power_users}
        couplings = case["gas_to_power_couplings"]
        reference = solve_dispatch(nx.DiGraph(), pg, -1000, ps, {}, pdemand,
                                   power_priorities=pp, thermal_nodes=[c["power_bus"] for c in couplings])
        from fuel_market import fuel_nominations
        contracts = dict(gd)
        nominations, procurement = fuel_nominations(
            couplings, pg, reference, contracts,
            {u: values.get(month, 1.) for u, values in case.get("fuel_procurement_multipliers", {}).items()})
        # Nomination and physical procurement capacity are distinct. The
        # explicit scenario selects whether the original contract is a hard cap.
        fuel_limit_mode=case.get("fuel_delivery_limit_mode","contract_and_plant")
        gd.update({c["gas_user"]: generation_fuel_limit(contracts[c["gas_user"]],
                   c["coefficient"],pg[0][c["power_bus"]]["capacity"],fuel_limit_mode) for c in couplings})
        balancing_limits = (None if balancing_fraction is None else
                            {u: contracts[u] * balancing_fraction for u in nominations})
        nominal_renewables = sum(float(power_network.loc[(power_network.start == 0) & (power_network.end == n), "capacity"].sum()) * cf
                                 for n, cf in base.items())
        available_renewables = sum(pg[0][n]["capacity"] for n in scalers)
        result = dispatch_with_storage(gg, pg, gs, ps, gd, pdemand, couplings,
                                       case["renewable_nodes"], configs, soc, gp, pp,
                                       enabled=case.get("storage_dispatch_enabled", True),
                                       allow_discharge=renewable_support_needed(available_renewables,sum(pdemand.values())),
                                       fuel_nominations=nominations, fuel_balancing_limits=balancing_limits,
                                       storage_policy=case.get('storage_policy','adequacy'))
        if max(result["balance_error"], result["fuel_error"]) > 1e-5:
            raise RuntimeError("Gas/electric conservation check failed")
        row = {"sample_id": i+1, "month": month, "episode_id": block,
               "hour_in_episode": episode_hour, "episode_hours": block_hours}
        for node in case.get("gas_failure_nodes", []):
            row[f"GNODE_{node}"] = "failed" if node in gas_failed else "normal"
        for node in case.get("power_failure_nodes", []):
            row[f"PBUS_{node}"] = "failed" if node in power_failed else "normal"
        row.update({f"CMP_{n}": c.state for n, c in compressors.items()})
        row.update({f"GEN_{n}": c.state for n, c in generators.items()})
        # A balancing purchase is an additional order, not unrequested delivery.
        plant_requests = {u: max(nominations[u], result["gas_served"][u]) for u in nominations}
        terminal_delivery = {u: max(0., min(gd[u], result["gas_served"][u]))
                             for u in gas_users if u not in plant_requests}
        available_fuel = fuel_deliverability(gg, gs, terminal_delivery, plant_requests)
        meta = dict(sample_id=i+1, month=month, episode_id=block, hour_in_episode=episode_hour,
                    episode_hours=block_hours,
                    step_duration_h=1., physical_version=PHYSICAL_VERSION,
                    network_balance_error=result["balance_error"], fuel_balance_error=result["fuel_error"])
        for c in couplings:
            user, bus, coeff = c["gas_user"], c["power_bus"], c["coefficient"]
            actual = result["flows"]["power"].get((0, bus), 0.)
            request = plant_requests[user]
            row[f"GTOP_{user}_{bus}"] = stage.discretize_service_ratio(1. if request <= 1e-6 else min(1., available_fuel[user]/request))
            details.append({**meta, "resource_type": "gas_generation", "coupling_id": c.get("coupling_id", ""),
                "gas_user": user, "power_bus": bus, "coefficient_1000m3_per_MWh": coeff,
                "gas_supply_1000m3": result["gas_served"][user], "actual_fuel_consumption_1000m3": actual*coeff,
                "requested_fuel_1000m3": request, "contract_fuel_limit_1000m3": contracts[user],
                "fuel_delivery_limit_mode": fuel_limit_mode,
                "nominal_contract_fuel_1000m3": contracts[user],
                "fuel_contract_is_hard_cap": fuel_limit_mode=="contract_and_plant",
                **procurement[user],
                "real_time_fuel_purchase_1000m3": result["fuel_recourse"][user],
                "balancing_fuel_limit_1000m3": gd[user] if balancing_limits is None else min(gd[user], balancing_limits[user]),
                "fuel_procurement_model": ("nomination_plus_capacity_limited_balancing" if balancing_limits is None
                                           else "hypothetical_contract_fraction_balancing"),
                "deliverable_fuel_1000m3": available_fuel[user],
                "fuel_service_measure": "simultaneous_capability_with_terminal_delivery_fixed; idle=satisfied",
                "generated_power_limit_MWh": gd[user]/coeff,
                "original_source_capacity_MWh": float(power_network.loc[(power_network.start==0)&(power_network.end==bus), "capacity"].sum()),
                "final_source_capacity_MWh": pg[0][bus]["capacity"], "actual_generation_MWh": actual,
                "generator_state": generators[bus].state, "generator_capacity_factor": generators[bus].capacity_factor})
        gas_ratios, power_ratios = [], []
        for user in gas_users:
            request = plant_requests.get(user, gd[user])
            service = available_fuel[user] if user in plant_requests else result["gas_served"][user]
            ratio = 1. if request <= 1e-6 else min(1., service/request)
            row[f"GUSER_{user}"] = stage.discretize_service_ratio(ratio)
            row[f"PHYS__ratio__GUSER_{user}"] = ratio
            row[f"PHYS__supply__GUSER_{user}"] = result["gas_served"][user]
            row[f"PHYS__demand__GUSER_{user}"] = request
            if user not in plant_requests:
                gas_ratios.append(ratio)
        for user in power_users:
            ratio = 1. if pdemand[user] <= 1e-6 else min(1., result["power_served"][user]/pdemand[user])
            row[f"PUSER_{user}"] = stage.discretize_service_ratio(ratio)
            row[f"PHYS__ratio__PUSER_{user}"] = ratio
            row[f"PHYS__supply__PUSER_{user}"] = result["power_served"][user]
            row[f"PHYS__demand__PUSER_{user}"] = pdemand[user]
            power_ratios.append(ratio)
        for n, cf in scalers.items():
            kind = case["renewable_nodes"][n]
            actual = result["flows"]["power"].get((0, n), 0.) + result["renewable_charge"].get(n, 0.)
            row[f"REN_{kind.upper()}_{n}"] = stage.discretize_renewable_factor(kind, cf)
            details.append({**meta, "resource_type": kind, "power_bus": n,
                            "final_source_capacity_MWh": pg[0][n]["capacity"], "actual_generation_MWh": actual,
                            "renewable_curtailment_MWh": max(0., pg[0][n]["capacity"]-actual),
                            "generated_power_limit_MWh": pg[0][n]["capacity"]})
        for kind in ["wind", "solar"]:
            factors = [v for n,v in scalers.items() if case["renewable_nodes"][n] == kind]
            if factors:
                row[f"{kind.upper()}_CF"] = stage.discretize_renewable_factor(kind, float(np.mean(factors)))
        for n, storage in result["storage"].items():
            row[f"STOR_{n}"] = storage["state"]
            row[f"STOR_{n}_SOC"] = stage.discretize_storage_soc(storage["soc_ratio_after"])
            details.append({**meta, **storage, "resource_type": "h2_battery_storage", "power_bus": n,
                "asset_id": f"H2_{n}", "coupling_state": storage["state"],
                "generated_power_limit_MWh": storage["dispatch_to_grid_MWh"],
                "final_source_capacity_MWh": storage["dispatch_to_grid_MWh"],
                "monthly_power_demand_MWh": sum(pdemand.values()),
                "non_storage_capacity_MWh": sum(pg[0][n]["capacity"] for n in pg.successors(0) if n not in configs),
                "renewable_support_index": float(np.mean(list(scalers.values()))) if scalers else 0.,
                "storage_energy_capacity_MWh": configs[n]["energy_capacity_MWh"],
                "storage_power_capacity_MW": configs[n]["power_capacity_MW"], "storage_event_duration_h": 1.,
                "storage_min_soc_ratio": configs[n]["min_soc_ratio"],
                "storage_charge_efficiency": configs[n]["charge_efficiency"],
                "storage_discharge_efficiency": configs[n]["discharge_efficiency"]})
        row["GAS_SYSTEM"] = stage.discretize_service_ratio(float(np.mean(gas_ratios)))
        row["POWER_SYSTEM"] = stage.discretize_service_ratio(float(np.mean(power_ratios)))
        row["IES_SYSTEM"] = stage.discretize_service_ratio(min(float(np.mean(gas_ratios)), float(np.mean(power_ratios))))
        rows.append(row)
        if progress_label and (i == 0 or (i+1) % 240 == 0 or i+1 == n_samples):
            print(f"{progress_label}: {i+1}/{n_samples} hourly states; block={block+1}, elapsed={time.time()-epoch:.1f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(details), {
        "physical_version": PHYSICAL_VERSION, "n_samples": n_samples, "seed": seed,
        "block_hours": block_hours, "step_hours": 1, "transition_matrix_time_unit": "assumed_one_hour",
        "weather_source": "synthetic_hourly_disaggregation_of_representative_monthly_profiles",
        "initial_storage": "minimum_SOC_each_independent_block; no free usable initial hydrogen",
        "gas_generation_service": "simultaneous_deliverable_fuel / planned_request; terminal_delivery_fixed; idle=served; NOT_actual_fuel_utilization",
        "gas_system_scope": "end_users_excluding_internal_gas_to_power_conversion",
        "fuel_procurement": "price_elastic_nomination_plus_balancing; 25pct_thermal_equivalent_premium",
        "fuel_delivery_limit_mode": case.get("fuel_delivery_limit_mode","contract_and_plant"),
    }
