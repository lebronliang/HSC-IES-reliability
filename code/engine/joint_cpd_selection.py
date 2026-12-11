"""Train-only, episode-blocked selection of the joint gas/power service CPD."""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier


CANDIDATES = (
    dict(name="shallow", depth=2, leaf_fraction=.04, leaf_floor=16, strength=8.),
    dict(name="moderate", depth=4, leaf_fraction=.02, leaf_floor=8, strength=4.),
    dict(name="regularized", depth=6, leaf_fraction=.02, leaf_floor=8, strength=8.),
    dict(name="legacy", depth=8, leaf_fraction=.01, leaf_floor=4, strength=1.),
)


def bn_source_hash():
    root = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((root / name).read_bytes() for name in (
        "offline_bn_inference.py", "structured_cpds.py", "joint_cpd_selection.py"))).hexdigest()


def fit_tree(x, y, states, config, weights=None):
    weights=np.ones(len(y)) if weights is None else np.asarray(weights,float)
    tree = DecisionTreeClassifier(criterion="log_loss", max_depth=config["depth"],
        min_samples_leaf=max(config["leaf_floor"], int(np.ceil(len(y)*config["leaf_fraction"]))),
        random_state=0).fit(x, y, sample_weight=weights)
    counts = np.bincount(y, weights=weights, minlength=states).astype(float)
    prior = (counts + .5) / (weights.sum() + .5*states)
    probabilities, leaf_counts = {}, {}
    assigned = tree.apply(x)
    for leaf in np.unique(assigned):
        c = np.bincount(y[assigned == leaf], weights=weights[assigned==leaf], minlength=states)
        probabilities[str(leaf)] = ((c + config["strength"]*prior) /
                                   (c.sum()+config["strength"])).tolist()
        leaf_counts[str(leaf)] = int(np.sum(assigned==leaf))
    return tree, probabilities, leaf_counts


def select_joint_tree(x, y, episodes, states, policy="nested", weights=None):
    """No outer test rows, labels, root distribution or priors enter this fit."""
    if policy not in ("nested", "legacy"):
        raise ValueError(f"Unknown joint CPD policy: {policy}")
    blocks = np.sort(np.unique(episodes))
    weights=np.ones(len(y)) if weights is None else np.asarray(weights,float)
    report = dict(policy=policy, training_episode_ids=blocks.tolist(),
                  selection_metric="episode_mean_multiclass_brier", candidates=[], folds=[])
    if policy == "legacy":
        chosen = CANDIDATES[-1]
        report["status"] = "fixed_legacy"
    elif len(blocks) < 6:
        chosen = CANDIDATES[1]
        report["status"] = "insufficient_episodes_fixed_regularized_fallback"
    else:
        folds = []
        for fold in range(3):
            heldout = blocks[np.arange(len(blocks)) % 3 == fold]
            test = np.isin(episodes, heldout)
            folds.append(test)
            report["folds"].append(dict(train=blocks[~np.isin(blocks, heldout)].tolist(),
                                         validation=heldout.tolist()))
        for candidate in CANDIDATES:
            scores, score_weights = [], []
            for test in folds:
                tree, probabilities, _ = fit_tree(x[~test], y[~test], states, candidate, weights[~test])
                predicted = np.asarray([probabilities[str(i)] for i in tree.apply(x[test])])
                loss = np.sum((predicted - np.eye(states)[y[test]])**2, axis=1)
                for block in np.unique(episodes[test]):
                    scores.append(float(loss[episodes[test] == block].mean()))
                    score_weights.append(float(weights[test][episodes[test]==block].mean()))
            average=float(np.average(scores,weights=score_weights))
            variance_numerator=np.sum(np.square(score_weights)*np.square(np.asarray(scores)-average))
            dispersion=float(np.sqrt(variance_numerator)/np.sum(score_weights)*
                             np.sqrt(len(scores)/(len(scores)-1)))
            report["candidates"].append(dict(**candidate, mean_brier=average,standard_error=dispersion))
        best = min(report["candidates"], key=lambda c: c["mean_brier"])
        cutoff = best["mean_brier"] + best["standard_error"]
        # A predeclared one-SE preference for a smaller tree, not outer-test tuning.
        chosen_name = next(c["name"] for c in report["candidates"] if c["mean_brier"] <= cutoff)
        chosen = next(c for c in CANDIDATES if c["name"] == chosen_name)
        report.update(status="nested_episode_selection", one_se_cutoff=float(cutoff))
    report["selected"] = chosen
    report["dispersion_scope"]="Training-block model-selection heuristic, not a reliability confidence interval"
    tree, probabilities, counts = fit_tree(x, y, states, chosen,weights)
    return tree, probabilities, counts, report
