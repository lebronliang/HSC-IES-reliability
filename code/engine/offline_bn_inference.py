"""Fixed physical BN edges with compact tree CPDs and explicit joint-root context.

The JSON is the complete CPD representation. CSV exports tree leaves rather
than the exponentially large Cartesian table. Raw joint-parent support is
reported separately from unconditional fallback (zero for the tree model).
"""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

VERSION = 1
SERVICE_STATES = ["served", "degraded", "shortage"]


def deterministic_probabilities(spec, samples):
    if spec["deterministic_cpd"] in {"gas_projection", "power_projection"}:
        pair = samples["SYSTEM_SERVICE_PAIR"]
        indices = pair // 3 if spec["deterministic_cpd"] == "gas_projection" else pair % 3
        return np.eye(3)[indices]
    indices = np.maximum.reduce([samples[p] for p in spec["parents"]])
    return np.eye(len(spec["states"]))[indices]


def fit_bn(evidence, edges, prior_strength=1.0, structured=True, joint_cpd_policy="nested", graph_policy=None):
    graph_policy = graph_policy or ("root_projection" if structured else "legacy")
    if not np.isfinite(prior_strength) or prior_strength <= 0:
        raise ValueError("BN prior strength must be positive")
    if "lag" in edges and edges.lag.fillna(0).ne(0).any():
        raise ValueError("V12 fixed BN requires lag-zero edges; do not merge independent blocks")
    evidence = evidence.copy()
    weights=evidence.get("trajectory_weight",pd.Series(1.,index=evidence.index)).to_numpy(float)
    if not np.isfinite(weights).all() or (weights<=0).any():
        raise ValueError("BN importance weights must be positive and finite")
    evidence["_BN_SAMPLE_WEIGHT"]=weights/weights.mean()
    edges = edges.copy()
    if structured and "hour_in_episode" in evidence:
        evidence["OPERATING_HOUR"] = (evidence.hour_in_episode.astype(int) % 24).astype(str)
        evidence["EPISODE_DAY"] = (evidence.hour_in_episode.astype(int) // 24).astype(str)
        targets = [n for n in evidence if n.startswith(("GUSER_", "PUSER_", "GTOP_")) or n.endswith("_SYSTEM")]
        edges = pd.concat([edges, pd.DataFrame({"from": "OPERATING_HOUR", "to": targets, "lag": 0})], ignore_index=True)
        edges = pd.concat([edges, pd.DataFrame({"from": "EPISODE_DAY", "to": targets, "lag": 0})], ignore_index=True)
    graph = nx.DiGraph()
    graph.add_edges_from(zip(edges["from"].astype(str), edges["to"].astype(str)))
    graph.add_nodes_from(c for c in evidence if c.startswith(("GUSER_", "PUSER_"))
                         or c in {"GAS_SYSTEM", "POWER_SYSTEM", "IES_SYSTEM"})
    if "IES_SYSTEM" in graph:
        systems = ["GAS_SYSTEM", "POWER_SYSTEM"]
        if not set(systems).issubset(evidence):
            raise ValueError("IES_SYSTEM requires both subsystem states")
        codes = evidence[systems].apply(lambda c: c.map(dict(zip(SERVICE_STATES, range(3)))))
        expected = codes.max(axis=1).map(dict(enumerate(SERVICE_STATES)))
        if codes.isna().any().any() or not expected.eq(evidence.IES_SYSTEM).all():
            raise ValueError("Evidence violates deterministic IES = worst subsystem state")
        graph.remove_edges_from(list(graph.in_edges("IES_SYSTEM")))
        graph.add_edges_from((s, "IES_SYSTEM") for s in systems)
        if nx.has_path(graph, systems[0], systems[1]) or nx.has_path(graph, systems[1], systems[0]):
            raise ValueError("Joint subsystem Rao-Blackwell inference requires no subsystem ancestry")
        # Fit the joint service outcome, not two conditionally independent
        # surrogates. This preserves residual gas/power co-shortage dependence.
        parents = sorted(set(graph.predecessors(systems[0])) | set(graph.predecessors(systems[1])))
        pair = "SYSTEM_SERVICE_PAIR"
        evidence[pair] = evidence.GAS_SYSTEM.astype(str) + "|" + evidence.POWER_SYSTEM.astype(str)
        graph.add_node(pair)
        for node in systems:
            graph.remove_edges_from(list(graph.in_edges(node)))
            graph.add_edge(pair, node)
        graph.add_edges_from((p, pair) for p in parents)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Fixed BN contains a cycle")
    original_edges = list(graph.edges)
    if graph_policy not in {"root_projection", "legacy"}:
        raise ValueError("Unknown predictive graph policy")
    if graph_policy == "root_projection":
        if not structured:
            raise ValueError("Root projection requires structured CPDs")
        roots = {n for n in graph if graph.in_degree(n) == 0}
        deterministic = {"GAS_SYSTEM", "POWER_SYSTEM", "IES_SYSTEM"} if "SYSTEM_SERVICE_PAIR" in graph else set()
        projected = {n: sorted(nx.ancestors(graph, n) & roots) for n in graph
                     if n not in roots and n not in deterministic}
        for node, parents in projected.items():
            graph.remove_edges_from(list(graph.in_edges(node)))
            graph.add_edges_from((parent, node) for parent in parents)
    missing = set(graph) - set(evidence)
    if missing:
        raise ValueError(f"BN nodes missing from evidence: {sorted(missing)}")
    if evidence.empty or evidence[list(graph)].isna().any().any():
        raise ValueError("BN training evidence must be nonempty and complete")
    nodes = list(nx.lexicographical_topological_sort(graph))
    # Use stable Python-object categorical keys across pandas 2.x/3.x string
    # backends; physical numeric columns and episode identifiers stay untouched.
    for node in nodes:
        evidence[node] = evidence[node].astype(object)
    specs = {}
    for node in nodes:
        values = evidence[node].astype(str)
        if node == "SYSTEM_SERVICE_PAIR":
            states = [a+"|"+b for a in SERVICE_STATES for b in SERVICE_STATES]
        elif node.startswith(("GUSER_", "PUSER_", "GTOP_")) or node.endswith("_SYSTEM"):
            states = SERVICE_STATES
        elif node.startswith(("CMP_", "GEN_")):
            states = ["normal", "degraded", "failed"]
        elif node.startswith(("GNODE_", "PBUS_")):
            states = ["normal", "failed"]
        else:
            states = sorted(values.unique().tolist())
        if not set(values).issubset(states):
            raise ValueError(f"Unexpected states for {node}: {set(values)-set(states)}")
        parents = sorted(graph.predecessors(node))
        counts = evidence.groupby(node,observed=True)["_BN_SAMPLE_WEIGHT"].sum().reindex(states,fill_value=0).to_numpy(float)
        # A weak marginal prior, not one pseudo-observation per enormous table cell.
        prior = (counts + .5) / (counts.sum() + .5 * len(states))
        entries = []
        compact_projected = (structured and graph_policy == "root_projection" and
                             node not in {"GAS_SYSTEM", "POWER_SYSTEM", "IES_SYSTEM"})
        if parents and not compact_projected:
            for key, group in evidence.groupby(parents, observed=True, sort=True):
                key = key if isinstance(key, tuple) else (key,)
                c = group.groupby(node,observed=True)["_BN_SAMPLE_WEIGHT"].sum().reindex(states,fill_value=0).to_numpy(float)
                p = (c + prior_strength * prior) / (c.sum() + prior_strength)
                entries.append({"parent_values": list(map(str, key)), "probabilities": p.tolist(),
                                "sample_count": len(group)})
        specs[node] = {"parents": parents, "states": states, "backoff": prior.tolist(),
                       "observed_configurations": entries, "sample_count": len(evidence)}
        if parents and compact_projected:
            # The projected predictor uses the conditional tree, not this unused
            # empirical table. Keep support counts without duplicating every
            # high-dimensional parent tuple and its probabilities in JSON.
            specs[node]["observed_configuration_count"] = int(evidence[parents].drop_duplicates().shape[0])
        if node == "IES_SYSTEM":
            specs[node]["deterministic_cpd"] = "worst_subsystem_state"
            specs[node]["observed_configurations"] = [
                {"parent_values": [a, b], "probabilities": np.eye(3)[max(i, j)].tolist(),
                 "sample_count": int(((evidence[parents[0]] == a) & (evidence[parents[1]] == b)).sum())}
                for i, a in enumerate(SERVICE_STATES) for j, b in enumerate(SERVICE_STATES)]
        elif node in {"GAS_SYSTEM", "POWER_SYSTEM"} and "SYSTEM_SERVICE_PAIR" in graph:
            axis = 0 if node == "GAS_SYSTEM" else 1
            specs[node]["deterministic_cpd"] = "gas_projection" if axis == 0 else "power_projection"
            specs[node]["observed_configurations"] = [
                {"parent_values": [a+"|"+b], "probabilities": np.eye(3)[(i, j)[axis]].tolist(),
                 "sample_count": int(evidence.SYSTEM_SERVICE_PAIR.eq(a+"|"+b).sum())}
                for i, a in enumerate(SERVICE_STATES) for j, b in enumerate(SERVICE_STATES)]
    model = {"version": VERSION, "nodes": nodes, "cpds": specs, "prior_strength": prior_strength,
            "graph_policy": graph_policy, "original_fixed_edges": original_edges,
            "edges": [[a, b] for a, b in graph.edges],
            "unobserved_parent_rule": "node_marginal_dirichlet_backoff",
            "root_assumption": "roots factorize as in the supplied fixed DAG",
            "scope": "one month and one joint action; unconditional scenario marginals"}
    model["weighting"]={"method":"self_normalized_balance_weights" if not np.allclose(weights,1.) else "ordinary_sampling",
                        "raw_weight_sum":float(weights.sum()),
                        "hourly_weight_ESS_not_independent_sample_count":float(weights.sum()**2/np.square(weights).sum()),
                        "CPT_fit_is_not_claimed_finite_sample_unbiased":True}
    if structured:
        from structured_cpds import fit_structured_cpds
        model = fit_structured_cpds(model, evidence, joint_cpd_policy=joint_cpd_policy)
        if graph_policy == "root_projection":
            model["version"] = 18
            model["scope"] = ("Predictive root-ancestor projection refitted from training evidence; "
                "not an algebraically identical marginal of the old BN, not causal identification. "
                "Joint root context may include observed storage state; no arbitrary do-intervention claim.")
        return model
    return model


def infer_bn(model, draws=32768, seed=1729):
    """Rao-Blackwell marginals under independent ancestral BN draws.

    Draws sample only the stored BN, never networks, weather or physical flows.
    MC standard errors here are conditional on the fitted CPDs, not data CIs.
    """
    if model.get("graph_policy") == "root_projection":
        return infer_root_projected_bn(model)
    if draws < 256:
        raise ValueError("At least 256 BN inference draws are required")
    rng = np.random.default_rng(seed)
    samples, rows, audits = {}, [], []
    conditional = {}
    context_samples = {}
    context = model.get("joint_root_context")
    if context and context["configurations"]:
        entries = context["configurations"]
        chosen = rng.choice(len(entries), size=draws, p=[e["probability"] for e in entries])
        values = np.asarray([e["values"] for e in entries], dtype=int)[chosen]
        context_samples = {n: values[:, i] for i, n in enumerate(context["roots"])}
    for node in model["nodes"]:
        spec = model["cpds"][node]
        parents, states = spec["parents"], spec["states"]
        probabilities = np.tile(spec["backoff"], (draws, 1))
        matched = np.zeros(draws, dtype=bool)
        if parents:
            cardinalities = [len(model["cpds"][p]["states"]) for p in parents]
            # Mixed radix keys avoid strings and preserve parent configuration identity.
            if np.prod(np.array(cardinalities, dtype=object)) >= 2**63:
                raise ValueError(f"Parent index exceeds int64 for {node}")
            keys = np.zeros(draws, dtype=np.int64)
            for parent, card in zip(parents, cardinalities):
                keys = keys * card + samples[parent]
            lookup = {}
            for entry in spec["observed_configurations"]:
                key = 0
                for parent, card, value in zip(parents, cardinalities, entry["parent_values"]):
                    key = key * card + model["cpds"][parent]["states"].index(value)
                lookup[key] = entry["probabilities"]
            unique, inverse = np.unique(keys, return_inverse=True)
            table = np.array([lookup.get(int(k), spec["backoff"]) for k in unique])
            probabilities = table[inverse]
            matched = np.array([int(k) in lookup for k in unique])[inverse]
        else:
            matched[:] = True
        if "deterministic_cpd" in spec:
            probabilities = deterministic_probabilities(spec, samples)
            matched[:] = True
        elif "tree_cpd" in spec:
            from structured_cpds import tree_probabilities
            probabilities = tree_probabilities(spec, samples, model)
        elif node in context_samples:
            probabilities = np.eye(len(states))[context_samples[node]]
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.):
            raise ValueError(f"Invalid CPD normalization: {node}")
        uniforms = rng.random(draws)
        samples[node] = np.minimum((uniforms[:, None] > probabilities.cumsum(axis=1)).sum(axis=1), len(states)-1)
        conditional[node] = probabilities
        if "deterministic_cpd" in spec:
            # All three reported marginals integrate the SAME learned joint CPD.
            joint = conditional["SYSTEM_SERVICE_PAIR"].reshape(draws, 3, 3)
            probabilities = np.zeros((draws, 3))
            for i in range(3):
                for j in range(3):
                    state = i if node == "GAS_SYSTEM" else j if node == "POWER_SYSTEM" else max(i, j)
                    probabilities[:, state] += joint[:, i, j]
        mean = probabilities.mean(axis=0)
        error = probabilities.std(axis=0, ddof=1) / np.sqrt(draws)
        for state, p, se in zip(states, mean, error):
            rows.append({"node": node, "state": state, "probability": float(p),
                         "bn_inference_mc_se": float(se), "bn_inference_draws": draws})
        audits.append({"node": node, "parent_count": len(parents),
                       "observed_parent_configurations": len(spec["observed_configurations"]),
                       "backoff_fraction": float(1.-matched.mean()),
                       "unconditional_backoff_fraction": 0. if "tree_cpd" in spec or "deterministic_cpd" in spec or not parents else float(1.-matched.mean()),
                       "cpd_estimator": "deterministic" if "deterministic_cpd" in spec else "regularized_tree" if "tree_cpd" in spec else "joint_root_context",
                       "training_sample_count": spec["sample_count"]})
    return pd.DataFrame(rows), pd.DataFrame(audits)


def infer_root_projected_bn(model):
    """Exact finite-context BN integration; no physical simulation or MC draws."""
    from structured_cpds import tree_probabilities
    context = model["joint_root_context"]
    entries = context["configurations"]
    if not entries:
        raise ValueError("Exact inference requires a nonempty joint root context")
    weights = np.asarray([x["probability"] for x in entries], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1.):
        raise ValueError("Invalid context weights")
    samples = {n: np.array([x["values"][i] for x in entries], dtype=int)
               for i, n in enumerate(context["roots"])}
    conditional, rows, audits = {}, [], []
    for node in model["nodes"]:
        spec = model["cpds"][node]
        if node in samples:
            values = np.eye(len(spec["states"]))[samples[node]]
        elif "deterministic_cpd" in spec:
            joint = conditional["SYSTEM_SERVICE_PAIR"].reshape(len(entries), 3, 3)
            values = np.zeros((len(entries), 3))
            for i in range(3):
                for j in range(3):
                    state = i if node == "GAS_SYSTEM" else j if node == "POWER_SYSTEM" else max(i, j)
                    values[:, state] += joint[:, i, j]
        else:
            if not set(spec["parents"]).issubset(samples):
                raise ValueError(f"Non-root predictive parent in projected BN: {node}")
            values = tree_probabilities(spec, samples, model)
        if not np.isfinite(values).all() or (values < -1e-12).any() or not np.allclose(values.sum(axis=1), 1.):
            raise ValueError(f"Invalid projected CPD: {node}")
        conditional[node] = values
        for state, probability in zip(spec["states"], weights @ values):
            rows.append(dict(node=node, state=state, probability=float(probability),
                bn_inference_mc_se=0., bn_inference_draws=0, bn_inference_contexts=len(entries),
                inference_method="exact_finite_joint_root_context"))
        audits.append(dict(node=node, parent_count=len(spec["parents"]),
            observed_parent_configurations=spec.get("observed_configuration_count",len(spec["observed_configurations"])),
            backoff_fraction=0., unconditional_backoff_fraction=0.,
            cpd_estimator="root_projected_conditional_tree", training_sample_count=spec["sample_count"]))
    return pd.DataFrame(rows), pd.DataFrame(audits)


def export_cpts(model):
    rows = []
    for node in model["nodes"]:
        spec = model["cpds"][node]
        context = model.get("joint_root_context", {})
        if node in context.get("roots", []):
            idx = context["roots"].index(node)
            probs = np.zeros(len(spec["states"]))
            for entry in context["configurations"]:
                probs[entry["values"][idx]] += entry["probability"]
            for state, probability in zip(spec["states"], probs):
                rows.append({"node": node, "parents": '["EXOGENOUS_CONTEXT"]',
                             "parent_state": "marginal; deterministic context CPD in bn_model.json",
                             "state": state, "probability": probability,
                             "sample_count": spec["sample_count"], "cpd_kind": "joint_root_marginal"})
            continue
        if "tree_cpd" in spec:
            for leaf, probabilities in spec["tree_cpd"]["leaf_probabilities"].items():
                for state, probability in zip(spec["states"], probabilities):
                    rows.append({"node": node, "parents": json.dumps(spec["parents"]),
                                 "parent_state": f"tree_leaf_{leaf}; rules in bn_model.json",
                                 "state": state, "probability": probability,
                                 "sample_count": spec["tree_cpd"]["leaf_counts"][leaf],
                                 "cpd_kind": "conditional_tree_leaf"})
            continue
        entries = list(spec["observed_configurations"])
        if "deterministic_cpd" not in spec:
            entries.insert(0, {"parent_values": None, "probabilities": spec["backoff"], "sample_count": spec["sample_count"]})
        for entry in entries:
            for state, probability in zip(spec["states"], entry["probabilities"]):
                rows.append({"node": node, "parents": json.dumps(spec["parents"]),
                             "parent_state": json.dumps(entry["parent_values"]), "state": state,
                             "probability": probability, "sample_count": entry["sample_count"],
                             "cpd_kind": "deterministic" if "deterministic_cpd" in spec else "root_or_backoff" if entry["parent_values"] is None else "observed"})
    return pd.DataFrame(rows)


def offline_lookup(evidence, edges, empirical, prefix, draws=32768, seed=1729, prior_strength=1.):
    model = fit_bn(evidence, edges, prior_strength)
    probabilities, audit = infer_bn(model, draws, seed)
    path = Path(str(prefix)+"_bn_model.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(model, indent=2), encoding="utf-8")
    tmp.replace(path)
    probabilities.to_csv(str(prefix)+"_bn_marginals.csv", index=False)
    audit.to_csv(str(prefix)+"_bn_support_audit.csv", index=False)
    empirical.to_csv(str(prefix)+"_empirical_reliability.csv", index=False)
    lookup = empirical.copy()
    table = probabilities.pivot(index="node", columns="state", values="probability")
    for column, state in [("reliability_served", "served"), ("prob_degraded", "degraded"), ("prob_shortage", "shortage")]:
        lookup["empirical_"+column] = lookup[column]
        lookup[column] = [float(table.loc[node, state]) for node in lookup.node]
    lookup["weighted_service_score"] = lookup.reliability_served + .75 * lookup.prob_degraded
    lookup["reliability_source"] = "offline_bn_exact_root_context_v18"
    lookup["bn_inference_draws"] = 0
    lookup["bn_backoff_fraction"] = lookup.node.map(audit.set_index("node").backoff_fraction)
    lookup["bn_unconditional_backoff_fraction"] = lookup.node.map(audit.set_index("node").unconditional_backoff_fraction)
    lookup["bn_parameterization"] = "root_projected_tree_cpds_joint_service_v18"
    lookup["bn_inference_mc_se"] = lookup.node.map(probabilities[probabilities.state.eq("served")].set_index("node").bn_inference_mc_se)
    lookup["bn_minus_empirical"] = lookup.reliability_served - lookup.empirical_reliability_served
    pd.DataFrame(model["augmented_edges"], columns=["from", "to"]).to_csv(str(prefix)+"_bn_augmented_edges.csv", index=False)
    return export_cpts(model), lookup
