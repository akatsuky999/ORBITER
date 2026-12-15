from __future__ import annotations

from datetime import datetime

import numpy as np
import torch


def haversine(lng1, lat1, lng2, lat2):
    a, b, c, d = (
        np.radians(np.asarray(v, dtype=np.float64)) for v in (lng1, lat1, lng2, lat2)
    )
    z = np.sin((d - b) / 2) ** 2 + np.cos(b) * np.cos(d) * np.sin((c - a) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(np.clip(z, 0, 1)))


FORBIDDEN = {
    "label",
    "target",
    "selected_order_id",
    "next_chosen_idx",
    "next_order_id",
    "next_chosen_order_id",
    "route_label",
    "route_order",
    "full_future_seq",
    "full_future_ranks",
    "future_route",
    "ground_truth",
    "pickup_time",
    "completion",
    "completion_time",
    "route_eta",
    "next_completion_time",
}


def check_safe(value):
    if isinstance(value, dict):
        bad = FORBIDDEN.intersection(value)
        if bad:
            raise ValueError(
                f"future/label fields are not inference inputs: {sorted(bad)}"
            )
        for child in value.values():
            check_safe(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            check_safe(child)


def epoch(value):
    if isinstance(value, (int, float, np.integer)):
        return int(value)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("inference timestamps must carry an explicit timezone")
    return int(parsed.timestamp())


def public_order(record):
    result = {k: record[k] for k in ("order_id", "lng", "lat")}
    result["aoi_type"] = int(record.get("aoi_type") or 0)
    result["accept_s"] = epoch(record.get("accept_s", record.get("accept_time")))
    result["window_start_s"] = epoch(
        record.get(
            "window_start_s", record.get("time_window_start") or result["accept_s"]
        )
    )
    result["deadline_s"] = epoch(
        record.get("deadline_s", record.get("time_window_end"))
    )
    return result


class FeatureBuilder:
    def __init__(self, state, capacity=80, history_steps=12):
        self.state = state
        self.capacity, self.history_steps = (capacity, history_steps)
        self.mean, self.std = (np.asarray(state["mean"]), np.asarray(state["std"]))
        self.rider_codes = {str(v): i + 1 for i, v in enumerate(state["courier_ids"])}
        self.profiles = np.asarray(state["profiles"], np.float64)
        self.profile_mean = self.profiles[1:].mean(0)
        self.profile_std = np.maximum(self.profiles[1:].std(0), 1)

    def node_features(self, orders, tau, location, profile):
        xy = np.asarray([[c["lng"], c["lat"]] for c in orders], np.float64)
        accept = np.asarray([c["accept_s"] for c in orders])
        deadline = np.asarray([c["deadline_s"] for c in orders])
        midnight = (tau + 8 * 3600) // 86400 * 86400 - 8 * 3600
        distance = haversine(*location, xy[:, 0], xy[:, 1])
        raw = np.column_stack(
            [
                (accept - midnight) / 60,
                xy[:, 0],
                xy[:, 1],
                [c["aoi_type"] for c in orders],
                distance / max(profile[4], 1) * 100,
                distance,
                (deadline - accept) / 60,
                (deadline - tau) / 60,
            ]
        )
        value = (raw - self.mean) / self.std
        clip = float(self.state.get("clip", 10.0))
        continuous = [0, 1, 2, 4, 5, 6, 7]
        value[:, continuous] = np.clip(value[:, continuous], -clip, clip)
        return value.astype(np.float32)

    @staticmethod
    def pairwise(orders):
        xy = np.asarray([[o["lng"], o["lat"]] for o in orders], np.float64)
        return haversine(xy[:, None, 0], xy[:, None, 1], xy[None, :, 0], xy[None, :, 1])

    def build(self, decision, history, model):
        check_safe(decision)
        tau = epoch(decision.get("decision_time_s", decision.get("decision_time")))
        p = [float(decision["courier_lng"]), float(decision["courier_lat"])]
        candidates = [public_order(c) for c in decision["candidates"]]
        n, k = (len(candidates), self.capacity)
        if n < 2 or n > k or len({c["order_id"] for c in candidates}) != n:
            raise ValueError("invalid/over-capacity candidate set; refusing truncation")
        if (
            not np.isfinite(p).all()
            or not -180 <= p[0] <= 180
            or (not -90 <= p[1] <= 90)
        ):
            raise ValueError("invalid courier coordinates")
        for c in candidates:
            if (
                c["accept_s"] > tau
                or not -180 <= c["lng"] <= 180
                or (not -90 <= c["lat"] <= 90)
            ):
                raise ValueError("candidate not visible or has invalid coordinates")
        rider_code = self.rider_codes.get(str(decision["courier_id"]), 0)
        profile = self.profiles[rider_code]
        x = np.zeros((k, 8), np.float32)
        x[:n] = self.node_features(candidates, tau, p, profile)
        valid = np.arange(k) < n
        result = {
            "x": torch.from_numpy(x),
            "valid": torch.from_numpy(valid),
            "n": n,
            "decision_id": decision["decision_id"],
            "candidate_ids": [c["order_id"] for c in candidates],
            "courier": torch.tensor(
                np.r_[rider_code, (profile - self.profile_mean) / self.profile_std],
                dtype=torch.float32,
            ),
        }
        if model in ("deeproute", "drl4route"):
            return result
        safe_history = []
        for h in history or []:
            check_safe(h)
            observed = epoch(h["observed_completion_s"])
            if observed > tau or str(h["courier_id"]) != str(decision["courier_id"]):
                raise ValueError(
                    "context contains a future completion or a different courier"
                )
            o = public_order(h)
            if o["accept_s"] > observed:
                raise ValueError("completion context precedes acceptance")
            o["observed_completion_s"] = observed
            safe_history.append(o)
        safe_history.sort(key=lambda o: o["observed_completion_s"])
        safe_history = safe_history[-self.history_steps :]
        if model == "graph2route":
            if not safe_history or safe_history[-1]["observed_completion_s"] != tau:
                raise ValueError(
                    "Graph2Route requires observed context ending at this decision time"
                )
            return self.graph(result, candidates, safe_history, profile)
        if model == "mrgrp":
            return self.mrgrp(result, candidates, safe_history, tau, p, profile)
        raise ValueError(f"unknown model {model}")

    def graph(self, result, candidates, history, profile):
        bank = candidates + history
        n, h, total = (len(candidates), len(history), len(bank))
        size, steps = (self.capacity + self.history_steps, self.history_steps)
        if total > size:
            raise ValueError("graph context exceeds configured node bank")
        v = np.zeros((steps, size, 8), np.float32)
        e = np.zeros((steps, size, size, 4), np.float32)
        present = np.zeros((steps, size), bool)
        start = np.zeros((steps, 5), np.float32)
        distance = self.pairwise(bank)
        accept = np.asarray([c["accept_s"] for c in bank])
        deadline = np.asarray([c["deadline_s"] for c in bank])
        finish = np.r_[
            np.full(n, np.iinfo(np.int64).max),
            [c["observed_completion_s"] for c in history],
        ]
        static_e = np.stack(
            [
                distance / 1000,
                distance / max(profile[4], 1),
                (accept[:, None] - accept[None, :]) / 3600,
                (deadline[:, None] - deadline[None, :]) / 3600,
            ],
            axis=-1,
        ).astype(np.float32)
        for t, anchor in enumerate(history):
            tau = anchor["observed_completion_s"]
            location = [anchor["lng"], anchor["lat"]]
            available = (accept <= tau) & (finish > tau)
            available[n + t] = True
            present[t, :total] = available
            v[t, :total] = (
                self.node_features(bank, tau, location, profile) * available[:, None]
            )
            pair_mask = available[:, None] & available[None, :]
            e[t, :total, :total] = np.clip(static_e, -20, 20) * pair_mask[..., None]
            midnight = (tau + 8 * 3600) // 86400 * 86400 - 8 * 3600
            start[t] = [
                (anchor["accept_s"] - midnight) / 86400,
                (anchor["lng"] - self.mean[1]) / self.std[1],
                (anchor["lat"] - self.mean[2]) / self.std[2],
                (anchor["deadline_s"] - midnight) / 86400,
                (tau - midnight) / 86400,
            ]
        result.update(
            {
                "graph_v": torch.from_numpy(v),
                "graph_e": torch.from_numpy(e),
                "graph_present": torch.from_numpy(present),
                "start": torch.from_numpy(start),
                "history_length": h,
            }
        )
        return result

    def mrgrp(self, result, candidates, history, tau, p, profile):
        n, k = (len(candidates), self.capacity)
        if history:
            context = ([history[-2]] if len(history) > 1 else [history[-1]]) + [
                history[-1]
            ]
        else:
            stub = {
                "order_id": -1,
                "lng": p[0],
                "lat": p[1],
                "aoi_type": 0,
                "accept_s": tau,
                "window_start_s": tau,
                "deadline_s": tau,
            }
            context = [stub, stub]
        all_orders = context + candidates
        dist = np.zeros((k + 2, k + 2), np.float32)
        dist[: n + 2, : n + 2] = self.pairwise(all_orders)
        angle = np.zeros_like(dist)
        xy = np.asarray([[c["lng"], c["lat"]] for c in all_orders])
        dx = (xy[None, :, 0] - xy[:, None, 0]) * np.cos(np.radians(xy[:, None, 1]))
        dy = xy[None, :, 1] - xy[:, None, 1]
        angle[: n + 2, : n + 2] = np.degrees(np.arctan2(dy, dx))
        context_x = self.node_features(context, tau, p, profile)
        times = np.zeros((k, 3), np.float32)
        times[:n] = [
            [c["accept_s"] - tau, c["window_start_s"] - tau, c["deadline_s"] - tau]
            for c in candidates
        ]
        reference = np.zeros(k, np.int64)
        remaining = set(range(n))
        current = 1
        for step in range(n):
            selected = min(
                remaining,
                key=lambda j: (float(dist[current, j + 2]), candidates[j]["order_id"]),
            )
            reference[step] = selected
            remaining.remove(selected)
            current = selected + 2
        result.update(
            {
                "mr_dist": torch.from_numpy(dist),
                "mr_angle": torch.from_numpy(angle),
                "mr_context": torch.from_numpy(context_x),
                "mr_times": torch.from_numpy(times),
                "reference": torch.from_numpy(reference),
            }
        )
        return result
