"""Toy E: held-out operation order and chain length on CUDA."""

import argparse
import json
from dataclasses import asdict
from itertools import pairwise, product
from pathlib import Path

import torch
import torch.nn.functional as F

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

# Output indices for swap, reverse, left rotation and padding.
OPS = ((1, 0, 2, 3, 4, 5), (5, 4, 3, 2, 1, 0), (1, 2, 3, 4, 5, 0), (0, 1, 2, 3, 4, 5))
VARIANTS = ("independent", "shared", "numbered")


def programs(length, held):
    for p in product(range(3), repeat=length):
        if ((0, 1) in pairwise(p)) == held:
            yield p


def tables(device):
    return {
        (k, h): torch.tensor(list(programs(k, h)), device=device)
        for k in range(2, 9)
        for h in ([False, True] if k <= 4 else [False])
    }


def batch(bank, ops, k, held, n, rng):
    device = ops.device
    pool = bank[k, held]
    p = pool[torch.randint(len(pool), (n,), generator=rng, device=device)]
    # Random slots expose all eight positions even for short training chains.
    slots = torch.rand(n, 8, generator=rng, device=device).argsort(1)[:, :k].sort(1).values
    commands = torch.full((n, 8), 3, device=device).scatter_(1, slots, p)
    data = torch.rand(n, 16, generator=rng, device=device).argsort(1)[:, :6]
    target = data
    for op in p.unbind(1):
        target = target.gather(1, ops[op])
    queries = torch.arange(20, 26, device=device).expand(n, -1)
    return torch.cat((data, commands + 16, queries), 1), target


def fit(variant, seed, steps, device, *, supervise=False):
    device = require_gpu(device)
    torch.manual_seed(seed)
    cfg = SparkConfig(
        vocab_size=26,
        max_seq_len=20,
        d_model=64,
        d_ff=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        recurrence_type="unrolled" if variant == "independent" else "looped",
        prelude_layers=0,
        core_layers=1,
        loop_steps=4,
        coda_layers=0,
        loop_step_embedding=variant == "numbered",
    )
    model = SparkModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    bank = tables(device)
    ops = torch.tensor(OPS, device=device)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    states = []
    if supervise:
        if variant != "shared":
            raise ValueError("Prefix supervision requires the shared core")
        hook = model.backbone.layers[0].register_forward_hook(
            lambda module, inputs, output: states.append(output[0][:, -6:])
        )
    for i in range(steps):
        states.clear()
        x, y = batch(bank, ops, 2 + i % 3, False, 128, rng)
        logits = model(x)[0][:, -6:, :16]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        if supervise:
            # Undo the last one and two commands to obtain the two prefix targets.
            commands = x[:, 6:14] - 16
            indices = (commands != 3).long().cumsum(1)
            target = y
            for offset, state in enumerate((states[2], states[1])):
                last = ((indices == 2 + i % 3 - offset) & (commands != 3)).long().argmax(1)
                op = commands.gather(1, last[:, None]).squeeze(1)
                target = target.gather(1, ops[op].argsort(1))
                prefix_logits = model.lm_head(model.final_norm(state))[:, :, :16]
                loss = loss + 0.25 * F.cross_entropy(prefix_logits.flatten(0, 1), target.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    if supervise:
        hook.remove()
    return model.eval()


def train(variant, seed, steps, device):
    device = require_gpu(device)
    model = fit(variant, seed, steps, device)
    cfg = model.config
    bank = tables(device)
    ops = torch.tensor(OPS, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 2)
    metrics = {}
    with torch.no_grad():
        for k, h in bank:
            x, y = batch(bank, ops, k, h, 2048, rng)
            pred = torch.cat([model(t)[0][:, -6:, :16].argmax(-1) for t in x.split(128)])
            matches = (pred == y).sum(1)
            split = "held" if h else "seen" if k <= 4 else "long"
            metrics.setdefault(split, {})[k] = {
                "n": len(y),
                "exact": int((matches == 6).sum()),
                "correct_positions": torch.bincount(matches, minlength=7).tolist(),
            }
    return {
        "variant": variant,
        "config": asdict(cfg),
        "parameters": sum(p.numel() for p in model.parameters()),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--output-json", type=Path, default=Path("toy_composition.json"))
    args = parser.parse_args()
    device = require_gpu()
    rows = []
    for v in VARIANTS:
        row = train(v, args.seed, args.steps, device)
        print(v, row["metrics"], flush=True)
        rows.append(row)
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
    )
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
