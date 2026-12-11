"""Sample-balanced candidate selection using offline training results only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_refinement_plan(audit, samples=5000, top_k=5, per_metric=2,
                          per_price=2, peak_months=(7, 8, 9), peak_samples=1000,
                          selected=(), oracle=()):
    required = {"month", "action_id", "offline_sample_count", "power_price",
                "weighted_violation", "reward", "total_intervention_cost"}
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"Action audit is missing columns: {sorted(missing)}")
    if audit.duplicated(["month", "action_id"]).any():
        raise ValueError("Duplicate action-month rows in audit")
    if samples < 2 or min(top_k, per_metric, per_price) < 1:
        raise ValueError("Invalid refinement budget")
    if peak_samples < 0 or peak_samples == 1 or peak_samples > samples:
        raise ValueError("Peak samples must be zero or between 2 and final samples")
    rows = {}

    def include(row, reason, target_samples=samples):
        key = (int(row["month"]), str(row["action_id"]))
        if key not in rows:
            rows[key] = {"month": key[0], "action_id": key[1],
                         "existing_samples": int(row["offline_sample_count"]),
                         "refinement_samples": int(target_samples),
                         "selection_reason": reason}
        else:
            rows[key]["refinement_samples"] = max(rows[key]["refinement_samples"], target_samples)
            rows[key]["selection_reason"] += "+" + reason

    for month, group in audit.groupby("month", sort=True):
        group = group.copy()
        metrics = [c[7:] for c in group if c.startswith("target_")
                   and group[c].notna().any()]
        if not metrics:
            raise ValueError(f"No constraints for month {month}")
        values = group[[f"reliability_{m}" for m in metrics]].to_numpy(float)
        targets = group[[f"target_{m}" for m in metrics]].to_numpy(float)
        if not np.isfinite(values).all() or not np.isfinite(targets).all():
            raise ValueError(f"Non-finite constraint values for month {month}")
        # Nominal ranking avoids penalizing unexplored actions for having fewer samples.
        deficits = np.maximum(targets - values, 0.0)
        group["nominal_max_gap"] = deficits.max(axis=1)
        group["nominal_sum_gap"] = deficits.sum(axis=1)
        order = ["nominal_max_gap", "nominal_sum_gap", "total_intervention_cost", "action_id"]
        for _, row in group.sort_values(order).head(top_k).iterrows():
            include(row, "nominal_joint")
        for _, row in group.sort_values(["weighted_violation", "total_intervention_cost", "action_id"]).head(top_k).iterrows():
            include(row, "confidence_joint")
        for _, price_group in group.groupby("power_price", sort=True):
            for _, row in price_group.sort_values(order).head(per_price).iterrows():
                include(row, "power_price_stratum")
        for metric in metrics:
            metric_rank = group.sort_values(
                [f"reliability_{metric}", *order], ascending=[False, True, True, True, True])
            for _, row in metric_rank.head(per_metric).iterrows():
                include(row, "constraint_" + metric)
        objectives = np.column_stack([deficits, group["total_intervention_cost"].to_numpy(float)])
        nondominated = np.array([not np.any(np.all(objectives <= v, axis=1)
                                           & np.any(objectives < v, axis=1)) for v in objectives])
        for _, row in group.loc[nondominated].sort_values(order).head(top_k).iterrows():
            include(row, "pareto")
        if int(month) in peak_months and peak_samples:
            for _, row in group.iterrows():
                include(row, "peak_uniform_screen", peak_samples)
    index = audit.set_index(["month", "action_id"])
    for pairs, reason in [(selected, "selected_policy"), (oracle, "oracle")]:
        for key in pairs:
            if key not in index.index:
                raise ValueError(f"Policy action absent from audit: {key}")
            row = index.loc[key].copy()
            row["month"], row["action_id"] = key
            include(row, reason)
    price_columns = ["gas_price_residential", "gas_price_industrial",
                     "gas_price_power_generation", "power_price"]
    baseline = audit.loc[(audit[price_columns] - 1).abs().max(axis=1) < 1e-9]
    if len(baseline) != audit["month"].nunique():
        raise ValueError("Exactly one baseline action is required per month")
    for _, row in baseline.iterrows():
        include(row, "paired_baseline")
    return pd.DataFrame(rows.values()).sort_values(["month", "action_id"])


def feasibility_diagnostics(audit, refined_samples=5000):
    """Separate sample uncertainty from an estimated nominal action-grid deficit."""
    rows = []
    for month, group in audit.groupby("month"):
        metrics = [c[7:] for c in group if c.startswith("target_") and group[c].notna().any()]
        gaps = np.column_stack([(group[f"target_{m}"] - group[f"reliability_{m}"]).clip(lower=0)
                                for m in metrics])
        best_position = int(np.argmin(gaps.max(axis=1)))
        best = group.iloc[best_position]
        nominal = gaps.max(axis=1) <= 1e-9
        confident = group["all_targets_met"].astype(str).str.lower().isin(["true", "1"])
        high = group["offline_sample_count"] >= refined_samples
        for i, metric in enumerate(metrics):
            rows.append({"month": int(month), "metric": metric,
                         "nominal_feasible_count": int(nominal.sum()),
                         "confidence_feasible_count": int(confident.sum()),
                         "refined_action_count": int(high.sum()),
                         "total_action_count": len(group),
                         "best_nominal_joint_action": best.action_id,
                         "best_joint_samples": int(best.offline_sample_count),
                         "best_joint_value": float(best[f"reliability_{metric}"]),
                         "target": float(best[f"target_{metric}"]),
                         "best_joint_nominal_shortfall": float(gaps[best_position, i]),
                         "best_individual_nominal_shortfall": float(gaps[:, i].min()),
                         "diagnosis": "nominal_grid_deficit" if not nominal.any() else
                             ("confidence_or_sampling_gap" if not confident.any() else "estimated_feasible"),
                         "interpretation": "offline_estimate_not_physical_impossibility_or_validation"})
    return pd.DataFrame(rows)
