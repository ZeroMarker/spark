"""Compare fixed-budget CUDA training recipes, including Liger and compiled blocks."""

import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path

import torch

from scripts.dense_pilot import train
from spark.experiment import gpu_metadata, require_gpu


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("dense_scan.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = []
    report = {**gpu_metadata(device), "liger": version("liger-kernel"), "rows": rows}
    for compiled, fused, sizes in [
        (False, False, [1, 2, 4]),
        (False, True, [1, 2, 4]),
        (True, False, [4]),
        (True, True, [4]),
    ]:
        for size in sizes:
            gc.collect()
            torch.cuda.empty_cache()
            row = train(
                "bf16",
                32,
                args.seed,
                device,
                micro_batch=size,
                accumulation=4 // size,
                fused_ce=fused,
                compile_blocks=compiled,
            )
            rows.append(row)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(compiled, fused, size, row["tokens_per_second"], row["after"], flush=True)


if __name__ == "__main__":
    main()
