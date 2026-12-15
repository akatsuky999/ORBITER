import json
from math import isclose
from pathlib import Path


_REVIEW = {"offline": "offline_review", "llm": "critic_approved"}


def city_summary(run):
    n = run["n"]
    counts = run["terminations"].copy()
    changed = run["changed"]
    corrected = run["corrected"]
    regressed = run["regressed"]
    if any(
        type(v) is not int or v < 0
        for v in (n, changed, corrected, regressed, *counts.values())
    ):
        raise ValueError("invalid_counts")
    if not n or sum(counts.values()) != n:
        raise ValueError("termination_count")
    if not (0 <= run["acc1"] <= run["acc3"] <= 1 and run["acc1"] <= run["mrr"] <= 1):
        raise ValueError("invalid_metrics")
    if not corrected + regressed <= changed <= n:
        raise ValueError("change_count")
    if not isclose(run["delta_acc1"], (corrected - regressed) / n, abs_tol=1e-12):
        raise ValueError("delta_acc1")

    mode = run["mode"]
    if mode == "fusion":
        if counts != {"fusion": n} or changed:
            raise ValueError("fusion_counts")
    else:
        allowed = {"budget_exhausted", _REVIEW[mode]}
        if mode == "llm":
            allowed.update(("controller_error", "critic_error"))
        if not counts.keys() <= allowed:
            raise ValueError("review_mode")
        counts.setdefault("budget_exhausted", 0)
        counts["review_completed"] = counts.pop(_REVIEW[mode], 0)

    return dict(
        n=n,
        acc1=run["acc1"],
        acc3=run["acc3"],
        mrr=run["mrr"],
        sampled_stats=dict(
            terminations=counts,
            changed=changed,
            corrected=corrected,
            regressed=regressed,
            delta_acc1=run["delta_acc1"],
        ),
    )


def summarize(directory: Path):
    result = {}
    mode = None
    for path in sorted(directory.glob("*_agent.log")):
        city = path.name.removesuffix("_agent.log").capitalize()
        if not city or city in result:
            raise ValueError(f"duplicate_or_empty_city: {path.name}")
        run = json.loads(path.read_text(encoding="utf8"))
        if run.get("source") != "agent_run" or run.get("mode") not in (
            *_REVIEW,
            "fusion",
        ):
            raise ValueError(f"invalid_run: {path.name}")
        if mode is not None and mode != run["mode"]:
            raise ValueError("mixed_modes")
        mode = run["mode"]
        result[city] = city_summary(run)
    if not result:
        raise ValueError("no *_agent.log files")
    payload = json.dumps(result, indent=2, allow_nan=False)
    with (directory / "MAIN.log").open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")
    return result
