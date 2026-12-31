"""Compare parameter sharing at equal execution depth on two WikiText passes."""

import argparse
import gc
import json
from pathlib import Path

import torch

from scripts.dense_pilot import train
from scripts.wiki_compare import load_corpus
from spark.experiment import gpu_metadata, require_gpu


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("wiki_loops.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    data, valid, byte_count, assets = load_corpus(device)
    corpus = (torch.cat([data, data]), valid, byte_count, assets)
    rows = []
    report = {**gpu_metadata(device), "passes": 2, "rows": rows}
    for seed in args.seeds:
        for loops in (1, 2, 4):
            gc.collect()
            torch.cuda.empty_cache()
            row = train(
                "fp16",
                512,
                seed,
                device,
                micro_batch=2,
                accumulation=2,
                variant="mla" if loops == 1 else "mla_looped",
                kv_rank=128,
                mla_loops=loops,
                corpus=corpus,
                eval_steps=(64, 128, 192, 256, 320, 384, 448),
            )
            row["core_repeats"] = loops
            rows.append(row)
            print(seed, loops, row["after"], flush=True)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
