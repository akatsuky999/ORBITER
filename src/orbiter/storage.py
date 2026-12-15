import json
from datetime import datetime
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq

from .schemas import DecisionPoint, HistoryRecord


def rows(path):
    path = Path(path)
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def read_decisions(path, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError("limit")
    items = [DecisionPoint.model_validate(row) for row in islice(rows(path), limit)]
    if not items or len({d.decision_id for d in items}) != len(items):
        raise ValueError("decision_ids")
    if len({d.city for d in items}) != 1:
        raise ValueError("mixed_cities")
    return items


def read_history(path, decisions, cap):
    if cap < 1:
        raise ValueError("history_cap")
    path = Path(path)
    if path.suffix == ".parquet":
        file = pq.ParquetFile(path)
        keys = file.read(columns=["decision_id", "decision_time", "city", "split"])
        if any(c.null_count for c in keys.columns):
            raise ValueError("history_null")
        if set(keys["city"].unique().to_pylist()) != {decisions[0].city} or set(
            keys["split"].unique().to_pylist()
        ) != {"train"}:
            raise ValueError("history_scope")
        ids = keys["decision_id"].to_pylist()
        times = keys["decision_time"].to_pylist()
        if len(set(ids)) != len(ids) or set(ids).intersection(
            d.decision_id for d in decisions
        ):
            raise ValueError("history_overlap")
        order = sorted(
            range(len(ids)),
            key=lambda i: (
                datetime.fromisoformat(times[i])
                if isinstance(times[i], str)
                else times[i],
                ids[i],
            ),
        )
        take = set(order[-cap:])
        selected = []
        start = 0
        for batch in file.iter_batches(batch_size=1024):
            end = start + batch.num_rows
            indices = [i - start for i in range(start, end) if i in take]
            if indices:
                selected.extend(batch.take(indices).to_pylist())
            start = end
    else:
        selected = list(rows(path))
    if any(row.get("split") != "train" for row in selected):
        raise ValueError("history_split")
    history = sorted(
        (HistoryRecord.model_validate(r) for r in selected),
        key=lambda r: (r.decision_time, r.decision_id),
    )
    if not history or history[-1].decision_time.date() >= min(
        d.decision_time.date() for d in decisions
    ):
        raise ValueError("train_test_day_overlap")
    if any(r.city != decisions[0].city for r in history):
        raise ValueError("history_city")
    known = {r.decision_id for r in history}
    if len(known) != len(history) or known.intersection(
        d.decision_id for d in decisions
    ):
        raise ValueError("history_overlap")
    return history[-cap:]
