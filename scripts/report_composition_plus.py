"""Validate and tabulate saved Toy E+ GPU counts without running a model."""

import argparse
import json
from pathlib import Path


def compare_baseline(report, previous):
    for key in ("seed", "steps", "batch_size", "optimizer", "lr", "ops", "held_pair", "precision"):
        if report[key] != previous[key]:
            raise ValueError(f"Different {key}")
    shared = next(row for row in previous["rows"] if row["variant"] == "shared")
    if shared["config"] != report["config"]:
        raise ValueError("Different shared model configuration")
    observed = report["rows"][0]["metrics"]
    for split, lengths in shared["metrics"].items():
        for k, old in lengths.items():
            if old["n"] != report["n"] or old["exact"] != observed[split][k]["4"]:
                print("Baseline differs", split, k, old["exact"], observed[split][k]["4"])


def summarize(report):
    if report["device"].split(":")[0] != "cuda" or not all(
        report.get(key) for key in ("gpu", "cuda", "torch")
    ):
        raise ValueError("CUDA metadata required")
    n = report["n"]
    rows = report["rows"]
    if n != 2048 or [row["supervise"] for row in rows] != [False, True]:
        raise ValueError("Expected two paired runs of 2048 samples per condition")
    if rows[0]["paired"]["inputs"] != rows[1]["paired"]["inputs"]:
        raise ValueError("Probe inputs differ")
    for sample in rows[0]["paired"]["inputs"]:
        if (
            len(sample) != 20
            or len(set(sample[:6])) != 6
            or [op for op in sample[6:14] if op != 19] != [16, 17]
            or sample[14:] != list(range(20, 26))
        ):
            raise ValueError("Invalid forward probe")
    for row in rows:
        metrics = row["metrics"]
        print("supervise", row["supervise"])
        for split, lengths in (("seen", range(2, 5)), ("held", range(2, 5)), ("long", range(5, 9))):
            for policy in ["4", "matched", "8"] if split == "long" else ["4"]:
                counts = [
                    metrics[split][str(k)][str(k) if policy == "matched" else policy]
                    for k in lengths
                ]
                if any(not 0 <= v <= n for v in counts):
                    raise ValueError("Invalid hit count")
                print(split, policy, counts, f"{100 * sum(counts) / (n * len(counts)):.3f}%")
        paired = row["paired"]
        if len(paired["inputs"]) != n:
            raise ValueError("Missing inputs")
        for name in ("forward", "backward", "swap", "reverse"):
            probe = paired["probes"][name]
            counts = probe["matches"]
            if (
                min(counts.values()) < 0
                or sum(counts.values()) != n
                or len(probe["predictions"]) != n
                or any(len(p) != 6 or min(p) < 0 or max(p) > 15 for p in probe["predictions"])
                or set(counts) != {"forward", "backward", "swap", "reverse", "identity", "other"}
            ):
                raise ValueError("Invalid paired record")
            if name == "forward" and counts[name] != metrics["held"]["2"]["4"]:
                raise ValueError("Order probe differs from held pair")
            print(name, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    report = json.loads(args.record.read_text())
    summarize(report)
    if args.baseline:
        compare_baseline(report, json.loads(args.baseline.read_text()))
