from pathlib import Path

import numpy as np

from ..disagreement import minmax_normalize
from ..schemas import DecisionPoint, ProposalBundle, ProposerScores
from ..storage import rows
from .reliability import Reliability

RULES = ("distance_greedy", "deadline_greedy", "weighted_rule")
STATISTICAL = ("lightgbm", "xgboost")
NEURAL = ("deeproute", "graph2route", "drl4route", "mrgrp")
PANEL = RULES + STATISTICAL + NEURAL


def rules(d):
    distance = [o.distance_to_courier_m for o in d.candidates]
    deadline = [o.deadline_remaining_s for o in d.candidates]
    waiting = [o.wait_time_s for o in d.candidates]
    dist, slack, wait = map(minmax_normalize, (distance, deadline, waiting))
    return dict(
        distance_greedy=[-x for x in distance],
        deadline_greedy=[-x for x in deadline],
        weighted_rule=[
            0.5 * (1 - s) + 0.4 * (1 - a) + 0.1 * w
            for a, s, w in zip(dist, slack, wait)
        ],
    )


def bundle(d, outputs, reliability):
    if type(d) is not DecisionPoint:
        raise TypeError("inference_state")
    scores = []
    for name, values in outputs.items():
        family = (
            "heuristic"
            if name in RULES
            else "statistical"
            if name in STATISTICAL
            else "deep"
        )
        scores.append(
            ProposerScores(
                name=name,
                family=family,
                scores=tuple(values),
                contextual_reliability=reliability.estimate(name, d),
            )
        )
    return ProposalBundle(
        decision_id=d.decision_id,
        candidate_ids=d.candidate_ids,
        proposers=tuple(scores),
    )


def aligned(row, d):
    ids = row["candidate_ids"]
    if len(ids) != len(d.candidates) or set(ids) != set(d.candidate_ids):
        raise ValueError("candidate_set")
    if row.get("score_direction", "higher_is_better") != "higher_is_better":
        raise ValueError("score_direction")
    mapping = dict(zip(ids, row["scores"], strict=True))
    scores = tuple(float(mapping[i]) for i in d.candidate_ids)
    if not np.isfinite(scores).all():
        raise ValueError("proposer_score")
    return scores


def catalog(directory, decisions):
    wanted = {d.decision_id: d for d in decisions}
    outputs = {key: {} for key in wanted}
    for name in PANEL:
        for row in rows(Path(directory) / (name + ".jsonl")):
            key = row["decision_id"]
            if key not in wanted:
                continue
            if name in outputs[key] or row["name"] != name:
                raise ValueError("catalog_identity")
            outputs[key][name] = aligned(row, wanted[key])
        if any(name not in r for r in outputs.values()):
            raise ValueError("incomplete_" + name)
    return outputs


def frozen(decisions, history, directory, calibration=None):
    reliability = Reliability()
    if calibration:
        if Path(directory).samefile(calibration):
            raise ValueError("calibration_catalog")
        data = catalog(calibration, history)
        for d in history:
            for name, values in data[d.decision_id].items():
                reliability.update(d, name, values)
    outputs = catalog(directory, decisions)
    for d in decisions:
        yield bundle(d, outputs[d.decision_id], reliability)


def features(d):
    return np.array(
        [
            [
                o.wait_time_s,
                o.deadline_remaining_s,
                o.distance_to_courier_m,
                o.lng - d.courier_lng,
                o.lat - d.courier_lat,
                o.aoi_type or 0,
                sum(q.aoi_id == o.aoi_id for q in d.candidates),
                (o.time_window_start - d.decision_time).total_seconds()
                if o.time_window_start
                else 0,
            ]
            for o in d.candidates
        ],
        dtype=np.float32,
    )


def train_models(history, transform=features, include_mlp=True):
    from lightgbm import LGBMClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    x = np.concatenate([transform(d) for d in history])
    y = np.array(
        [int(i == d.selected_order_id) for d in history for i in d.candidate_ids]
    )
    models = {
        "lightgbm": LGBMClassifier(
            n_estimators=80, num_leaves=15, n_jobs=1, random_state=0, verbosity=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=80, max_depth=4, n_jobs=1, random_state=0
        ),
        "candidate_mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=300, tol=0.001, random_state=0
            ),
        ),
    }
    if not include_mlp:
        models.pop("candidate_mlp")
    for model in models.values():
        model.fit(x, y)
    return models


def predict(models, d, transform=features):
    values = rules(d)
    if models:
        x = transform(d)
        for name, m in models.items():
            values[name] = (
                m.booster_.predict(x, num_threads=1)
                if name == "lightgbm"
                else m.predict_proba(x)[:, 1]
            )
    return values


def local(decisions, history, learned):
    reliability = Reliability()
    if learned:
        days = sorted({d.decision_time.date() for d in history})
        if len(days) < 2:
            raise ValueError("calibration_days")
        cutoff = days[min(len(days) - 1, int(len(days) * 0.8))]
        fit = [r for r in history if r.decision_time.date() < cutoff]
        models = train_models(fit)
        holdout = [r for r in history if r.decision_time.date() >= cutoff]
    else:
        models = {}
        holdout = history
    for r in holdout:
        for name, scores in predict(models, r).items():
            reliability.update(r, name, scores)
    for d in decisions:
        yield bundle(d, predict(models, d), reliability)
