"""Paired order probes and inference-depth extrapolation for Toy E."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from scripts.toy_composition import OPS, batch, fit, tables
from spark.experiment import gpu_metadata, require_gpu


def predict(model, x):
    return torch.cat([model(t)[0][:, -6:, :16].argmax(-1) for t in x.split(128)])


def paired(model, x, ops):
    data = x[:, :6]
    slots = x[:, 6:14]
    swap = data[:, ops[0]]
    reverse = data[:, ops[1]]
    answers = {
        "forward": swap[:, ops[1]],
        "backward": reverse[:, ops[0]],
        "swap": swap,
        "reverse": reverse,
        "identity": data,
    }
    probes = {}
    for name, commands in {
        "forward": slots,
        "backward": torch.where(slots == 19, 19, 33 - slots),
        "swap": slots.masked_fill(slots == 17, 19),
        "reverse": slots.masked_fill(slots == 16, 19),
    }.items():
        pred = predict(model, torch.cat((data, commands, x[:, 14:]), 1))
        counts = {key: int((pred == target).all(1).sum()) for key, target in answers.items()}
        counts["other"] = len(x) - sum(counts.values())
        probes[name] = {"matches": counts, "predictions": pred.tolist()}
    return {"inputs": x.tolist(), "probes": probes}


@torch.no_grad()
def evaluate(model, seed, device):
    device = require_gpu(device)
    bank = tables(device)
    ops = torch.tensor(OPS, device=device)
    rng = torch.Generator(device=device).manual_seed(seed + 2)
    metrics = {}
    for k, h in bank:
        x, y = batch(bank, ops, k, h, 2048, rng)
        if k == 2 and h:
            probes = paired(model, x, ops)
        split = "held" if h else "seen" if k <= 4 else "long"
        result = {}
        for depth in [4, k, 8] if 4 < k < 8 else [4, 8] if k == 8 else [4]:
            model.backbone.steps = depth
            model.backbone.execution_order = [0] * depth
            result[depth] = int((predict(model, x) == y).all(1).sum())
        metrics.setdefault(split, {})[k] = result
    model.backbone.steps = 4
    model.backbone.execution_order = [0] * 4
    return {"metrics": metrics, "paired": probes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--output-json", type=Path, default=Path("toy_composition_plus.json"))
    args = parser.parse_args()
    device = require_gpu()
    rows = []
    for supervise in (False, True):
        model = fit("shared", args.seed, args.steps, device, supervise=supervise)
        row = evaluate(model, args.seed, device)
        print(supervise, row["metrics"], flush=True)
        rows.append({"supervise": supervise, **row})
    report = dict(
        **gpu_metadata(device),
        seed=args.seed,
        steps=args.steps,
        batch_size=128,
        optimizer="AdamW",
        lr=0.003,
        precision="fp32",
        ops=OPS,
        held_pair=[0, 1],
        rows=rows,
        config=asdict(model.config),
        n=2048,
        prefix_weight=0.25,
    )
    args.output_json.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
