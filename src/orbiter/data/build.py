import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import BuildConfig
from .decision_points import DecisionPointBuilder

CANDIDATE_SCHEMA = pa.struct(
    [
        ("order_id", pa.int64()),
        ("lng", pa.float64()),
        ("lat", pa.float64()),
        ("aoi_id", pa.string()),
        ("aoi_type", pa.int64()),
        ("region_id", pa.string()),
        ("accept_time", pa.string()),
        ("time_window_start", pa.string()),
        ("time_window_end", pa.string()),
        ("distance_to_courier_m", pa.float64()),
        ("deadline_remaining_s", pa.float64()),
        ("wait_time_s", pa.float64()),
    ]
)
DECISION_SCHEMA = pa.schema(
    [
        ("decision_id", pa.string()),
        ("city", pa.string()),
        ("courier_id", pa.string()),
        ("decision_time", pa.string()),
        ("courier_lng", pa.float64()),
        ("courier_lat", pa.float64()),
        ("completed_today", pa.int64()),
        ("time_of_day_seconds", pa.int64()),
        ("day_of_week", pa.int64()),
        ("candidates", pa.list_(CANDIDATE_SCHEMA)),
    ]
)
LABEL_SCHEMA = pa.schema(
    [("decision_id", pa.string()), ("selected_order_id", pa.int64())]
)
HISTORY_SCHEMA = pa.schema(
    [*DECISION_SCHEMA, ("split", pa.string()), ("selected_order_id", pa.int64())]
)


class ParquetSink:
    def __init__(self, path: Path, schema: pa.Schema, batch_size: int = 2048):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.schema = schema
        self.batch_size = batch_size
        self.rows: list[dict[str, Any]] = []
        self.count = 0

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        self.count += 1
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()


def read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv" or path.name.endswith(".csv.gz"):
        return pd.read_csv(path)
    raise ValueError(f"unsupported raw input format: {path.name}")


def build(source: Path, output: Path, config: BuildConfig):
    if output.exists():
        raise FileExistsError("output_exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    builder = DecisionPointBuilder(read_raw(source), config)
    folder = Path(tempfile.mkdtemp(dir=output.parent))
    try:
        from contextlib import ExitStack

        with ExitStack() as stack:

            def sink(rel, schema):
                stream = ParquetSink(folder / rel, schema)
                stack.callback(stream.close)
                return stream

            states = {
                k: sink(k + "/decisions.parquet", DECISION_SCHEMA)
                for k in ("train", "test")
            }
            labels = {
                k: sink(k + "/labels.parquet", LABEL_SCHEMA) for k in ("train", "test")
            }
            history = sink("train/history.parquet", HISTORY_SCHEMA)
            for row in builder:
                states[row.split].add(row.decision)
                labels[row.split].add(row.label)
                if row.split == "train":
                    history.add(
                        {
                            **row.decision,
                            "split": "train",
                            "selected_order_id": row.label["selected_order_id"],
                        }
                    )
        if not builder.summary()["accounting_valid"]:
            raise ValueError("transition_count")
        folder.rename(output)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {k: v.count for k, v in states.items()}
