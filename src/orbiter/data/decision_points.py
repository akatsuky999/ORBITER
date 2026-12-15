from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .config import BuildConfig

REQUIRED_COLUMNS = (
    "order_id",
    "courier_id",
    "ds",
    "city",
    "accept_time",
    "pickup_time",
    "time_window_start",
    "time_window_end",
    "lng",
    "lat",
    "aoi_id",
    "aoi_type",
    "region_id",
)
EARTH_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class GeneratedDecision:
    decision: dict[str, Any]
    label: dict[str, Any]
    split: str


def _parse_time(values: pd.Series, config: BuildConfig) -> pd.Series:
    strings = values.astype("string")
    has_year = strings.str.match("^\\d{4}-", na=False)
    strings = strings.where(has_year, str(config.year) + "-" + strings)
    parsed = pd.to_datetime(strings, format="mixed", errors="coerce")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(
            config.timezone, ambiguous="NaT", nonexistent="NaT"
        )
    return parsed.dt.tz_convert(config.timezone)


def chronological_days(
    days: list[int], train_ratio: float
) -> tuple[list[int], list[int]]:
    ordered = sorted(set(days))
    if len(ordered) < 2:
        raise ValueError(
            "at least two service dates are required for a chronological train/test split"
        )
    count = max(1, min(len(ordered) - 1, int(round(len(ordered) * train_ratio))))
    return (ordered[:count], ordered[count:])


def candidate_permutation(
    order_ids: list[int], decision_id: str, seed: int
) -> list[int]:
    indices = sorted(range(len(order_ids)), key=order_ids.__getitem__)
    random.Random(f"{seed}:{decision_id}").shuffle(indices)
    return indices


def distances_m(
    lng: float, lat: float, lngs: np.ndarray, lats: np.ndarray
) -> np.ndarray:
    lon1, lat1 = (math.radians(lng), math.radians(lat))
    lon2, lat2 = (np.radians(lngs), np.radians(lats))
    value = (
        np.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))


def _seconds(series: pd.Series) -> np.ndarray:
    return series.array.as_unit("s").asi8


class DecisionPointBuilder:
    def __init__(self, frame: pd.DataFrame, config: BuildConfig):
        self.config = config
        self.stats: Counter[str] = Counter()
        self.candidate_histogram: Counter[int] = Counter()
        self._iterated = False
        self.frame = self._prepare(frame)
        self.train_days, self.test_days = chronological_days(
            self.frame["ds"].tolist(), config.train_ratio
        )
        self._train_days = set(self.train_days)

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(REQUIRED_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"raw data is missing columns: {sorted(missing)}")
        self.stats["input_rows"] = len(frame)
        wanted = list(REQUIRED_COLUMNS)
        gps_names = ("pickup_gps_time", "pickup_gps_lng", "pickup_gps_lat")
        if self.config.location_source == "safe_pickup_gps":
            missing_gps = set(gps_names) - set(frame.columns)
            if missing_gps:
                raise ValueError(f"safe_pickup_gps requires: {sorted(missing_gps)}")
            wanted.extend(gps_names)
        df = frame[wanted].copy()
        cities = set(df["city"].dropna().astype(str).str.lower().unique())
        if cities != {self.config.city} or df["city"].isna().any():
            raise ValueError(
                f"declared city {self.config.city} does not match raw cities {cities}"
            )

        def remove(mask: pd.Series, reason: str) -> None:
            nonlocal df
            self.stats[reason] += int(mask.sum())
            df = df.loc[~mask].copy()

        remove(df.duplicated(keep="first"), "dropped_exact_duplicates")
        for column in (
            "order_id",
            "courier_id",
            "ds",
            "aoi_id",
            "aoi_type",
            "region_id",
        ):
            numeric = pd.to_numeric(df[column], errors="coerce")
            df[column] = numeric
        numeric_ids = df[
            ["order_id", "courier_id", "ds", "aoi_id", "aoi_type", "region_id"]
        ]
        bad_ids = (~np.isfinite(numeric_ids)).any(axis=1) | (numeric_ids % 1 != 0).any(
            axis=1
        )
        remove(bad_ids, "dropped_invalid_ids")
        for column in numeric_ids.columns:
            df[column] = df[column].astype("int64")
        if df["order_id"].duplicated().any():
            raise ValueError(
                "conflicting duplicate order_id values; resolve raw task identity before building"
            )
        for raw, derived in (
            ("accept_time", "_accept"),
            ("pickup_time", "_pickup"),
            ("time_window_start", "_tw_start"),
            ("time_window_end", "_tw_end"),
        ):
            df[derived] = _parse_time(df[raw], self.config)
        remove(
            df[["_accept", "_pickup", "_tw_start", "_tw_end"]].isna().any(axis=1),
            "dropped_invalid_times",
        )
        remove(df["_accept"] > df["_pickup"], "dropped_accept_after_pickup")
        remove(df["_tw_start"] > df["_tw_end"], "dropped_reversed_time_windows")
        remove(df["_pickup"].dt.year != self.config.year, "dropped_wrong_year")
        remove(
            df["ds"] != df["_pickup"].dt.month * 100 + df["_pickup"].dt.day,
            "dropped_ds_mismatch",
        )
        for column in ("lng", "lat"):
            df[column] = pd.to_numeric(df[column], errors="coerce")
        coordinates_ok = (
            np.isfinite(df["lng"])
            & np.isfinite(df["lat"])
            & df["lng"].between(-180, 180)
            & df["lat"].between(-90, 90)
        )
        remove(~coordinates_ok, "dropped_invalid_coordinates")
        if self.config.location_source == "safe_pickup_gps":
            df["_gps_time"] = _parse_time(df["pickup_gps_time"], self.config)
            for column in ("pickup_gps_lng", "pickup_gps_lat"):
                df[column] = pd.to_numeric(df[column], errors="coerce")
        if df.empty:
            raise ValueError("no valid rows remain after raw-data validation")
        self.stats["valid_rows"] = len(df)
        self.stats["raw_couriers"] = df["courier_id"].nunique()
        self.stats["service_days"] = df["ds"].nunique()
        self.stats["tied_pickup_rows"] = int(
            df.duplicated(["courier_id", "ds", "_pickup"], keep=False).sum()
        )
        return df.sort_values(
            ["courier_id", "ds", "_pickup", "order_id"], kind="stable"
        ).reset_index(drop=True)

    def __iter__(self) -> Iterator[GeneratedDecision]:
        if self._iterated:
            raise RuntimeError(
                "a builder can only be iterated once; construct another to rerun"
            )
        self._iterated = True
        for (courier, ds), events in self.frame.groupby(
            ["courier_id", "ds"], sort=False
        ):
            self.stats["courier_days"] += 1
            if len(events) == 1:
                self.stats["single_event_courier_days"] += 1
                continue
            before = self.stats["decisions"]
            yield from self._courier_day(events, int(courier), int(ds))
            if self.stats["decisions"] > before:
                self.stats["courier_days_with_decisions"] += 1

    def _courier_day(
        self, events: pd.DataFrame, courier: int, ds: int
    ) -> Iterator[GeneratedDecision]:
        config = self.config
        n = len(events)
        ids = events["order_id"].to_numpy()
        accepts, pickups = (_seconds(events["_accept"]), _seconds(events["_pickup"]))
        deadlines = _seconds(events["_tw_end"])
        lngs, lats = (events["lng"].to_numpy(float), events["lat"].to_numpy(float))
        times = [t.isoformat() for t in events["_pickup"]]
        starts = [t.isoformat() for t in events["_tw_start"]]
        ends = [t.isoformat() for t in events["_tw_end"]]
        accept_strings = [t.isoformat() for t in events["_accept"]]
        aoi_ids = events["aoi_id"].astype(str).tolist()
        region_ids = events["region_id"].astype(str).tolist()
        aoi_types = events["aoi_type"].astype(int).tolist()
        split = "train" if ds in self._train_days else "test"
        static = [
            dict(
                order_id=int(ids[j]),
                lng=float(lngs[j]),
                lat=float(lats[j]),
                aoi_id=aoi_ids[j],
                aoi_type=aoi_types[j],
                region_id=region_ids[j],
                accept_time=accept_strings[j],
                time_window_start=starts[j],
                time_window_end=ends[j],
            )
            for j in range(n)
        ]
        for i in range(1, n):
            self.stats["attempted_transitions"] += 1
            anchor = i - 1
            tau = pickups[anchor]
            anchor_tied = anchor > 0 and pickups[anchor - 1] == tau or pickups[i] == tau
            next_tied = pickups[i] == tau or (
                i + 1 < n and pickups[i + 1] == pickups[i]
            )
            if anchor_tied or next_tied:
                self.stats["skipped_ambiguous_completion_times"] += 1
                continue
            visible = np.flatnonzero((accepts <= tau) & (pickups > tau))
            if len(visible) < 2:
                self.stats["skipped_fewer_than_two_candidates"] += 1
                continue
            if accepts[i] > tau:
                self.stats["skipped_next_order_not_visible"] += 1
                continue
            anchor_dt = events["_pickup"].iloc[anchor]
            courier_lng, courier_lat = (float(lngs[anchor]), float(lats[anchor]))
            location_source = "completed_stop"
            if config.location_source == "safe_pickup_gps":
                gps_dt = events["_gps_time"].iloc[anchor]
                gps_lng = float(events["pickup_gps_lng"].iloc[anchor])
                gps_lat = float(events["pickup_gps_lat"].iloc[anchor])
                if (
                    not pd.isna(gps_dt)
                    and gps_dt <= anchor_dt
                    and math.isfinite(gps_lng)
                    and math.isfinite(gps_lat)
                    and (-180 <= gps_lng <= 180)
                    and (-90 <= gps_lat <= 90)
                ):
                    courier_lng, courier_lat = (gps_lng, gps_lat)
                    location_source = "time_safe_pickup_gps"
            decision_id = (
                f"{config.city}:C{courier}:D{config.year}{ds:04d}:O{int(ids[anchor])}"
            )
            permutation = candidate_permutation(
                [int(ids[j]) for j in visible], decision_id, config.permutation_seed
            )
            ordered = visible[permutation]
            distances = distances_m(
                courier_lng, courier_lat, lngs[ordered], lats[ordered]
            )
            candidates = [
                {
                    **static[j],
                    "distance_to_courier_m": float(distances[k]),
                    "deadline_remaining_s": float(deadlines[j] - tau),
                    "wait_time_s": float(tau - accepts[j]),
                }
                for k, j in enumerate(ordered)
            ]
            selected = int(ids[i])
            if selected not in {c["order_id"] for c in candidates}:
                raise AssertionError(
                    "reconstruction failed to retain its visible next-order label"
                )
            decision = dict(
                decision_id=decision_id,
                city=config.city,
                courier_id=str(courier),
                decision_time=times[anchor],
                courier_lng=courier_lng,
                courier_lat=courier_lat,
                completed_today=int(np.searchsorted(pickups, tau, side="right")),
                time_of_day_seconds=anchor_dt.hour * 3600
                + anchor_dt.minute * 60
                + anchor_dt.second,
                day_of_week=anchor_dt.weekday(),
                candidates=candidates,
            )
            self.stats["decisions"] += 1
            self.stats[f"{split}_decisions"] += 1
            self.stats[f"location_{location_source}"] += 1
            self.candidate_histogram[len(candidates)] += 1
            yield GeneratedDecision(
                decision,
                dict(decision_id=decision_id, selected_order_id=selected),
                split,
            )

    def summary(self) -> dict[str, Any]:
        count = self.stats["decisions"]
        mean = (
            sum((n * freq for n, freq in self.candidate_histogram.items())) / count
            if count
            else None
        )
        variance = (
            sum(
                ((n - mean) ** 2 * freq for n, freq in self.candidate_histogram.items())
            )
            / count
            if count
            else None
        )
        excluded = sum(
            (
                self.stats[k]
                for k in (
                    "skipped_ambiguous_completion_times",
                    "skipped_fewer_than_two_candidates",
                    "skipped_next_order_not_visible",
                )
            )
        )
        return dict(
            counts=dict(self.stats),
            train_days=self.train_days,
            test_days=self.test_days,
            candidate_count_histogram={
                str(k): v for k, v in sorted(self.candidate_histogram.items())
            },
            candidate_count_mean=mean,
            candidate_count_std=math.sqrt(variance) if variance is not None else None,
            accounting_valid=self.stats["attempted_transitions"] == count + excluded,
        )
