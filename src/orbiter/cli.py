import argparse
import json
import os
import re
from pathlib import Path

import yaml

from .agent import OrbiterAgent
from .config import LLMEndpointConfig, Settings
from .data import BuildConfig
from .data.build import build
from .evaluation import evaluate, read_labels
from .llm import OpenAIStructuredClient
from .proposal.panel import frozen, local
from .schemas import ProposalBundle
from .storage import read_decisions, read_history, rows
from .summary import summarize
from .tools import HistoricalIndex


def settings_for(args):
    values = yaml.safe_load(args.settings.read_text())
    settings = Settings.model_validate(values)
    if args.opportunity_cost:
        settings = settings.model_copy(
            update={
                "agent": settings.agent.model_copy(update={"opportunity_cost": True})
            }
        )
    return settings


def endpoint(role, cfg):
    if cfg is None:
        model = os.getenv("ORBITER_" + role + "_MODEL")
        if not model:
            raise ValueError("missing_" + role.lower() + "_model")
        cfg = LLMEndpointConfig(
            model=model,
            api_mode="chat_completions",
            base_url=os.getenv("ORBITER_BASE_URL", "https://api.openai.com/v1"),
        )
    return OpenAIStructuredClient(cfg)


def from_file(path, decisions):
    wanted = {d.decision_id for d in decisions}
    found = {}
    for row in rows(path):
        if row["decision_id"] not in wanted:
            continue
        item = ProposalBundle.model_validate(row)
        if item.decision_id in found:
            raise ValueError("duplicate_proposal")
        found[item.decision_id] = item
    if found.keys() != wanted:
        raise ValueError("missing_proposal")
    for d in decisions:
        yield found[d.decision_id]


def proposals_for(args, decisions, history):
    if args.calibration_catalog and not args.catalog:
        raise ValueError("missing_catalog")
    if bool(args.weights) != bool(args.pickup):
        raise ValueError("weights_and_pickup")
    if args.weights:
        from .proposal.checkpoints import CheckpointPanel

        return CheckpointPanel(args.weights, args.pickup, history, decisions).score(
            decisions
        )
    if args.catalog:
        return frozen(decisions, history, args.catalog, args.calibration_catalog)
    if args.proposals:
        return from_file(args.proposals, decisions)
    return local(decisions, history, args.panel == "local")


def pipeline(args):
    settings = settings_for(args)
    decisions = read_decisions(args.decisions, args.limit)
    city = decisions[0].city
    if not re.fullmatch(r"[A-Za-z0-9_-]+", city):
        raise ValueError("city")
    destination = args.output / f"{city.capitalize()}_agent.log"
    if destination.exists():
        raise FileExistsError(destination.name)
    label_path = args.labels or args.decisions.with_name(
        "labels" + args.decisions.suffix
    )
    labels = read_labels(label_path, decisions)
    history = read_history(args.history, decisions, args.history_cap)
    bundles = proposals_for(args, decisions, history)
    controller = critic = None
    if args.mode == "llm":
        controller = endpoint("CONTROLLER", settings.controller)
        critic = endpoint("CRITIC", settings.critic)
    agent = OrbiterAgent(
        settings, HistoricalIndex(history), controller, critic, args.mode
    )
    result = evaluate(agent, decisions, bundles, labels)
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with destination.open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="orbiter")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    generate = cmds.add_parser("build")
    generate.add_argument("source", type=Path)
    generate.add_argument("output", type=Path)
    generate.add_argument("--city", required=True)
    generate.add_argument("--year", type=int, default=2022)
    generate.add_argument("--train-ratio", type=float, default=0.8)
    generate.add_argument("--permutation-seed", type=int, default=0)
    run = cmds.add_parser("run")
    run.add_argument("--labels", type=Path)
    run.add_argument("--decisions", required=True, type=Path)
    run.add_argument("--history", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--limit", type=int)
    run.add_argument("--history-cap", type=int, default=4096)
    run.add_argument(
        "--settings",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs" / "orbiter.yaml",
    )
    sources = run.add_mutually_exclusive_group()
    sources.add_argument("--catalog", type=Path)
    sources.add_argument("--weights", type=Path, nargs="+")
    run.add_argument("--pickup", type=Path)
    sources.add_argument("--panel", choices=["rules", "local"])
    run.add_argument("--calibration-catalog", type=Path)
    sources.add_argument("--proposals", type=Path)
    run.add_argument("--opportunity-cost", action="store_true")
    run.add_argument("--mode", choices=["llm", "offline", "fusion"], default="offline")
    aggregate = cmds.add_parser(
        "summarize",
        help="combine city runs into MAIN.log",
        description=(
            "Combine *_agent.log files from a single run mode. "
            "sampled_stats covers the evaluated decisions. review_completed counts "
            "offline_review or critic_approved. Original city logs are retained."
        ),
    )
    aggregate.add_argument("directory", type=Path, help="run output directory")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        result = build(
            args.source,
            args.output,
            BuildConfig(
                city=args.city,
                year=args.year,
                train_ratio=args.train_ratio,
                permutation_seed=args.permutation_seed,
            ),
        )
    elif args.cmd == "summarize":
        result = summarize(args.directory)
    else:
        result = pipeline(args)
    print(json.dumps(result, allow_nan=False))
