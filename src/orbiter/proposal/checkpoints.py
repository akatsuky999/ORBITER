import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from ..data import BuildConfig
from ..data.decision_points import REQUIRED_COLUMNS, _parse_time
from ..schemas import DecisionPoint
from .native import FeatureBuilder
from .panel import NEURAL, bundle, predict, train_models
from .reliability import Reliability


def load_factory():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    try:
        from ProposerTraining.adapters import make_model
    finally:
        sys.path.pop(0)
    return make_model


def group(d):
    t = d.decision_time
    return (d.courier_id, t.month * 100 + t.day)


class CompletedStops:
    def __init__(self, source, decisions):
        first = decisions[0]
        config = BuildConfig(city=first.city, year=first.decision_time.year)
        if any(d.decision_time.year != config.year for d in decisions):
            raise ValueError("mixed_year")
        keys = {group(d) for d in decisions}
        people = {int(p) for p, _ in keys}
        days = {day for _, day in keys}
        if source.suffix == ".parquet":
            chunks = [pd.read_parquet(source, columns=list(REQUIRED_COLUMNS))]
        else:
            chunks = pd.read_csv(
                source, usecols=list(REQUIRED_COLUMNS), chunksize=65536
            )
        stops = defaultdict(list)
        for df in chunks:
            df = df[
                df.courier_id.isin(people)
                & df.ds.isin(days)
                & (df.city.str.lower() == first.city)
            ].copy()
            if df.empty:
                continue
            for src, dest in (
                ("accept_time", "accept_s"),
                ("pickup_time", "observed_completion_s"),
                ("time_window_start", "window_start_s"),
                ("time_window_end", "deadline_s"),
            ):
                df[dest] = _parse_time(df[src], config)
            df = df.dropna(
                subset=[
                    "accept_s",
                    "observed_completion_s",
                    "window_start_s",
                    "deadline_s",
                    "lng",
                    "lat",
                    "order_id",
                    "aoi_type",
                ]
            )
            for row in df.itertuples():
                key = str(int(row.courier_id)), int(row.ds)
                t = row.observed_completion_s
                if (
                    key not in keys
                    or row.accept_s > t
                    or (t.month * 100 + t.day) != key[1]
                    or t.year != config.year
                ):
                    continue
                stops[key].append(
                    dict(
                        order_id=int(row.order_id),
                        courier_id=key[0],
                        lng=float(row.lng),
                        lat=float(row.lat),
                        aoi_type=int(row.aoi_type),
                        observed_completion_s=int(t.timestamp()),
                        accept_s=int(row.accept_s.timestamp()),
                        deadline_s=int(row.deadline_s.timestamp()),
                        window_start_s=int(row.window_start_s.timestamp()),
                    )
                )
        self.index = {}
        for key, records in stops.items():
            records.sort(key=lambda r: (r["observed_completion_s"], r["order_id"]))
            self.index[key] = ([r["observed_completion_s"] for r in records], records)

    def prefix(self, d, limit):
        times, records = self.index[group(d)]
        t = int(d.decision_time.timestamp())
        end = bisect_right(times, t)
        if not end or times[end - 1] != t or (end > 1 and times[end - 2] == t):
            raise ValueError("unknown_anchor")
        if any(r["order_id"] in d.candidate_ids for r in records[:end]):
            raise ValueError("already_served")
        return records[max(0, end - limit) : end]


class CheckpointPanel:
    def __init__(self, weights, pickup, history, decisions):
        factory = load_factory()
        self.networks = {}
        self.selection = {}
        for path in weights:
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if artifact.get("schema") != "orbiter-baseline-checkpoint-v1":
                raise ValueError("checkpoint_schema")
            cfg = artifact["config"].copy()
            name = cfg["model"]
            if (
                name not in NEURAL
                or name in self.networks
                or cfg["city"] != decisions[0].city
            ):
                raise ValueError("checkpoint_identity")
            state = artifact["feature_state"]
            if name == "deeproute":
                cfg.update(
                    heads=8,
                    layers=2,
                    normalization="batch",
                    clipping=10.0,
                    glimpses=1,
                    feedforward=512,
                )
            model = factory(cfg, 8, len(state["courier_ids"]) + 1)
            model.load_state_dict(artifact["model"], strict=True)
            model.eval().requires_grad_(False)
            self.networks[name] = (
                model,
                FeatureBuilder(state, cfg["capacity"], cfg["history_steps"]),
            )
            self.selection[name] = {
                k: artifact.get(k)
                for k in ("selection_split", "test_reused_for_selection", "epoch")
            }
        if set(self.networks) != set(NEURAL):
            raise ValueError("incomplete_panel")
        cutoff = max(1, int(len(history) * 0.8))
        calibration = history[cutoff:]
        self.stops = CompletedStops(pickup, [*decisions, *calibration])
        self.reliability = Reliability()
        if calibration:
            self.statistical = train_models(
                history[:cutoff], self.features, include_mlp=False
            )
            for record in calibration:
                visible = DecisionPoint.model_validate(
                    record.model_dump(exclude={"selected_order_id", "split"})
                )
                for name, scores in self.scores(visible).items():
                    self.reliability.update(record, name, scores)
        self.statistical = train_models(history, self.features, include_mlp=False)

    def features(self, d):
        builder = self.networks["deeproute"][1]
        visible = d.model_dump(mode="json", exclude={"selected_order_id", "split"})
        return builder.build(visible, None, "deeproute")["x"][
            : len(d.candidates)
        ].numpy()

    @torch.inference_mode()
    def scores(self, d):
        result = predict(self.statistical, d, self.features)
        for name in NEURAL:
            model, builder = self.networks[name]
            history = self.stops.prefix(d, builder.history_steps)
            sample = builder.build(d.model_dump(mode="json"), history, name)
            batch = {
                k: torch.as_tensor(v).unsqueeze(0)
                for k, v in sample.items()
                if k not in {"decision_id", "candidate_ids"}
            }
            result[name] = (
                model(batch).float().softmax(-1)[0, : len(d.candidates)].tolist()
            )
        return result

    def score(self, decisions):
        for d in decisions:
            yield bundle(d, self.scores(d), self.reliability)
