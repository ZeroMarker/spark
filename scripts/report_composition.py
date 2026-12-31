"""Check a Toy E GPU record and summarize paired exact-match comparisons."""

import argparse
import json
from pathlib import Path

LENGTHS = {"seen": range(2, 5), "held": range(2, 5), "long": range(5, 9)}


def scores(report):
    if report["device"].split(":")[0] != "cuda" or not all(
        report.get(key) for key in ("gpu", "torch", "cuda")
    ):
        raise ValueError("Expected CUDA metadata")
    rows = report["rows"]
    if [r["variant"] for r in rows] != ["independent", "shared", "numbered"]:
        raise ValueError("Expected all three variants in baseline-first order")
    results = {}
    for row in rows:
        values = {}
        for split, lengths in LENGTHS.items():
            counts = []
            for k in lengths:
                item = row["metrics"][split][str(k)]
                hist = item["correct_positions"]
                if (
                    len(hist) != 7
                    or min(hist) < 0
                    or sum(hist) != item["n"]
                    or item["n"] != 2048
                    or hist[-1] != item["exact"]
                ):
                    raise ValueError(f"Invalid counts for {row['variant']} {split} {k}")
                counts.append(hist[-1])
            values[split] = sum(counts) / (2048 * len(counts))
        results[row["variant"]] = values
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    report = json.loads(parser.parse_args().record.read_text())
    results = scores(report)
    base = results["independent"]
    print(report["gpu"], report["seed"], report["steps"])
    print("variant seen% held% long%")
    for variant, values in results.items():
        print(variant, *(f"{v * 100:.3f}" for v in values.values()))
        if variant != "independent":
            passed = abs(values["seen"] - base["seen"]) <= 0.01 and all(
                values[s] - base[s] >= 0.10 for s in ("held", "long")
            )
            print("PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
