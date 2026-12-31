"""A++: validate batch-wide early exit on a saved A+ checkpoint, CUDA only."""

import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from scripts.toy_adaptive_attnres import (
    build_common_kwargs,
    build_sweep_configs,
    generate_batch,
    run_experiment,
)
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

BATCHES = (1, 8, 32)
THRESHOLDS = (0.90, 0.95, 0.99)
N = 2048
WARMUP = 30
TIMED = 200


def datasets(seed, device):
    torch.manual_seed(seed)
    x, y, easy, hard = generate_batch(N, device)
    # Both single-query probes use 16 table tokens, separator and query.
    # Hard-only removes the preceding Easy answer and shifts Hard's position.
    return {
        "mixed": (x, {"easy": (easy, y[:, easy]), "hard": (hard, y[:, hard])}),
        "easy": (x[:, : easy + 1].contiguous(), {"easy": (easy, y[:, easy])}),
        "hard": (torch.cat((x[:, : easy - 1], x[:, hard - 1 :]), 1), {"hard": (easy, y[:, hard])}),
    }


def accurate(base, candidate):
    return all(candidate["hits"][q] >= count - 0.01 * N for q, count in base["hits"].items())


def select(rows):
    eligible = [r for r in rows[1:] if accurate(rows[0], r)]
    return min(eligible, key=lambda r: r["median_ms"])["threshold"] if eligible else None


@torch.inference_mode()
def measure(model, dataset, batch, thresholds):
    x, questions = dataset
    require_gpu(x.device)
    cfg = model.config
    chunks = x.split(batch)
    # Cycle ordering across batches to balance thermal drift. Synchronize before
    # and after the full forward, outside data generation and scoring.
    rows = []
    for threshold in thresholds:
        rows.append(
            {
                "threshold": threshold,
                "times": [],
                "loops": Counter(),
                "scores": [],
                "expected": [],
                "blockers": [],
            }
        )
    for i in range(-WARMUP, max(len(chunks), TIMED)):
        tokens = chunks[i % len(chunks)]
        start = i % len(rows)
        for row in rows[start:] + rows[:start]:
            cfg.halt_early_exit = row["threshold"] is not None
            cfg.halt_threshold = row["threshold"] or 0.99
            if 0 <= i < TIMED:
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
            logits, _, _ = model(tokens)
            if 0 <= i < TIMED:
                torch.cuda.synchronize()
                row["times"].append((time.perf_counter_ns() - begin) / 1e6)
            if not 0 <= i < len(chunks):
                continue
            metrics = model.backbone.last_metrics
            probs = metrics["halt_probs"]
            row["loops"][probs.size(-1)] += 1
            row["scores"].append(logits.argmax(-1))
            row["expected"].append(metrics["expected_steps"])
            if not cfg.halt_early_exit:
                row["blockers"].append(probs[:, :, :-1].sum(-1))
    for row in rows:
        pred = torch.cat(row.pop("scores"))
        expected = torch.cat(row.pop("expected"))
        times = row.pop("times")
        row["median_ms"] = statistics.median(times)
        row["p95_ms"] = sorted(times)[int(0.95 * TIMED) - 1]
        row["hits"] = {q: (pred[:, p] == y).sum().item() for q, (p, y) in questions.items()}
        row["expected_steps"] = {q: expected[:, p].mean().item() for q, (p, _) in questions.items()}
        row["actual_steps"] = sum(k * v for k, v in row["loops"].items()) / len(chunks)
        row["exit_rate"] = 1 - row["loops"][cfg.loop_steps] / len(chunks)
        blocks = row.pop("blockers")
        if blocks:
            mass = torch.cat(blocks)
            row["below_threshold_by_position_after_step3"] = {
                str(t): (mass < t).sum(0).tolist() for t in thresholds if t is not None
            }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/toy_a_plus.pt"))
    parser.add_argument("--output-json", type=Path, default=Path("toy_hard_exit.json"))
    parser.add_argument("--reuse", action="store_true", help="Evaluate a saved A++ checkpoint")
    args = parser.parse_args()
    device = require_gpu()
    name, cfg = build_sweep_configs(build_common_kwargs(128, 256), 4, [0.01], [0.5], 2.0, 0.01)[0]
    recipe = {
        "steps": 2500,
        "batch_size": 128,
        "lr": 0.003,
        "eval_every": 50,
        "eval_batch_size": 512,
        "seed": args.seed,
        "step_cost_delay": 600,
        "step_cost_warmup": 900,
    }
    report = {
        **gpu_metadata(device),
        "recipe": recipe,
        "config": asdict(cfg),
        "warmup": WARMUP,
        "timed": TIMED,
        "samples": N,
        "validation_seed": args.seed + 1,
        "test_seed": args.seed + 2,
    }
    if not args.reuse:
        if args.checkpoint.exists():
            parser.error("Checkpoint exists. Use --reuse or a new --checkpoint path.")
        train = run_experiment(name, cfg, device=device, checkpoint=args.checkpoint, **recipe)
        report["training"] = asdict(train)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if (
        saved["config"] != asdict(cfg)
        or saved["seed"] != args.seed
        or saved["steps"] != recipe["steps"]
    ):
        raise ValueError("Checkpoint does not match A+ configuration, seed or step count")
    model = SparkModel(SparkConfig(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["model"])
    val = datasets(args.seed + 1, device)["mixed"]
    report["validation"] = {}
    for batch in BATCHES:
        rows = measure(model, val, batch, (None, *THRESHOLDS))
        report["validation"][str(batch)] = rows
        print(
            "validation",
            batch,
            [(r["threshold"], r["median_ms"], r["hits"]) for r in rows],
            flush=True,
        )
    chosen = select(report["validation"]["1"])
    # Threshold 1.0 approximates a full loop with all three synchronization checks.
    report["check_control"] = measure(model, val, 1, (None, 1.0))
    report["threshold"] = chosen
    report["test"] = {}
    report["passed"] = False
    if chosen is not None:
        for label, data in datasets(args.seed + 2, device).items():
            report["test"][label] = {}
            for batch in BATCHES:
                rows = measure(model, data, batch, (None, chosen))
                report["test"][label][str(batch)] = rows
                print(
                    "test",
                    label,
                    batch,
                    [(r["median_ms"], r["actual_steps"], r["hits"]) for r in rows],
                    flush=True,
                )
        base, early = report["test"]["mixed"]["1"]
        report["passed"] = accurate(base, early) and early["median_ms"] <= 0.90 * base["median_ms"]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
