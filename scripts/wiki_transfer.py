"""WikiText-103 loop interventions with prefix-only halting."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.dense_pilot import train
from scripts.wiki_compare import load_corpus
from spark.experiment import gpu_metadata, require_gpu


@torch.no_grad()
def exits(model, valid, device, calibration):
    device = require_gpu(device)
    stack = model.backbone
    scores = []
    results = {}
    with torch.autocast("cuda", dtype=torch.float16):
        stack.exit_threshold = 2.0
        for window in calibration:
            model(window[:, : stack.exit_prefix])
            scores.append(stack.exit_score)
        threshold = torch.stack(scores).median().item()
        for label, cut in [("full", None), ("three", -2.0), ("adaptive", threshold)]:
            # A fixed three-pass run omits the gate and last core entirely.
            order = stack.execution_order
            if label == "three":
                start = stack.core_start + (stack.steps - 1) * stack.core_size
                stack.execution_order = order[:start] + order[start + stack.core_size :]
            stack.exit_threshold = cut if label == "adaptive" else None
            for window in valid[:5]:
                model(window[:, :-1])
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for window in valid:
                model(window[:, :-1])
            torch.cuda.synchronize(device)
            ms = 1000 * (time.perf_counter() - start) / len(valid)
            losses = []
            choices = []
            for window in valid:
                logits = model(window[:, :-1])[0]
                first = stack.exit_prefix - 1
                losses.append(
                    F.cross_entropy(
                        logits[:, first:].float().flatten(0, 1), window[:, first + 1 :].flatten()
                    )
                )
                if label == "adaptive":
                    choices.append(stack.exited)
            results[label] = {
                "ms": ms,
                "suffix_nats": torch.stack(losses).tolist(),
                "choices": choices,
            }
            stack.execution_order = order
        stack.exit_threshold = None
    return {
        "threshold": threshold,
        "prefix": stack.exit_prefix,
        "calibration": len(calibration),
        "paths": results,
    }


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("wiki_transfer.json"))
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["independent", "shared", "step", "anchor", "both"],
        default=["independent", "shared", "step", "anchor", "both"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data, valid, byte_count, assets = load_corpus(device, wiki103=True)
    corpus = (data[:2048], valid, byte_count, assets)
    rows = []
    report = {**gpu_metadata(device), "rows": rows}

    def benchmark(model, valid, device):
        return exits(model, valid, device, data[2048:])

    for name in args.variants:
        gc.collect()
        torch.cuda.empty_cache()
        shared = name != "independent"
        row = train(
            "fp16",
            512,
            args.seed,
            device,
            micro_batch=2,
            accumulation=2,
            variant="mla_looped" if shared else "mla",
            kv_rank=128,
            mla_loops=4,
            step_embedding=name in ("step", "both"),
            anchor_weight=0.1 if name in ("anchor", "both") else 0,
            corpus=corpus,
            eval_steps=(128, 256, 384),
            decode_benchmark=benchmark if shared else None,
        )
        row["intervention"] = name
        row["exit_eval"] = row.pop("decode")
        rows.append(row)
        print(name, row["after"], flush=True)
        args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
