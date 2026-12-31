"""Toy Lab B: 16 blocks of 16 tokens followed by summary and lookup queries."""

import argparse
import json
from pathlib import Path

import torch

from spark.config import SparkConfig
from spark.core.cache import MemoryCache
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

MIXERS = ("gqa", "gqa_sliding_window", "rg_memory", "rg_memory_unfold")
LENGTH = 258


def generate_batch(batch, device):
    # Labels 0..3, values 4..7, keys 8..23, noise 24..30, summary query 31.
    # Randomly permute keys to prevent learning absolute retrieval positions.
    def sample(limit, *shape):
        return torch.randint(limit, shape, device=device)

    labels = sample(4, batch, 16)
    counts = torch.zeros(batch, 4, device=device).scatter_add_(
        1, labels, torch.ones_like(labels, dtype=torch.float)
    )
    # Resolve ties uniformly without privileging a class.
    summary = (counts + torch.rand_like(counts)).argmax(1)
    keys = torch.rand(batch, 16, device=device).argsort(1) + 8
    values = sample(4, batch, 16) + 4
    blocks = sample(7, batch, 16, 16) + 24
    blocks[:, :, 0] = labels
    offsets = sample(14, batch, 16, 1) + 1
    blocks.scatter_(2, offsets, keys.unsqueeze(-1))
    blocks.scatter_(2, offsets + 1, values.unsqueeze(-1))
    which = sample(3, batch, 1)
    query = keys.gather(1, which)
    inputs = torch.cat((blocks.flatten(1), torch.full_like(query, 31), query), 1)
    targets = torch.full_like(inputs, -100)
    targets[:, -2] = summary
    targets[:, -1:] = values.gather(1, which)
    return inputs, targets


def answers(logits, targets, four_choice):
    """Restrict each query to its four possible answers in classification mode."""
    if not four_choice:
        return logits[:, -2:], targets[:, -2:]
    scores = torch.stack((logits[:, -2, :4], logits[:, -1, 4:8]), dim=1)
    return scores, targets[:, -2:] % 4


def run(mixer, args, device):
    device = require_gpu(device)
    cfg = SparkConfig(
        vocab_size=32,
        max_seq_len=LENGTH,
        d_model=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=64,
        mixer_type=mixer,
    )
    torch.manual_seed(args.seed)
    model = SparkModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    torch.manual_seed(args.seed + 1)
    for step in range(1, args.steps + 1):
        x, y = generate_batch(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(x)
        scores, labels = answers(logits, y, args.four_choice)
        loss = torch.nn.functional.cross_entropy(scores.flatten(0, 1), labels.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            print(mixer, step, float(loss.detach()), flush=True)
    model.eval()
    torch.manual_seed(args.seed + 2)
    hits = torch.zeros(2, device=device)
    with torch.no_grad():
        for start in range(0, args.eval_size, args.batch_size):
            x, y = generate_batch(min(args.batch_size, args.eval_size - start), device)
            logits, _, caches = model(x, use_cache=True)
            scores, labels = answers(logits, y, args.four_choice)
            hits += (scores.argmax(-1) == labels).sum(0)
        slots = sum(c.slots if isinstance(c, MemoryCache) else c[0].size(2) for c in caches)
    macro, lookup = (hits / args.eval_size).tolist()
    return {
        "mixer": mixer,
        "params": model.num_parameters(),
        "summary_acc": macro,
        "lookup_acc": lookup,
        "slots_per_layer": slots // cfg.n_layers,
        "cache_ratio": slots / (cfg.n_layers * LENGTH),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--four-choice", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=Path("results_rg.json"))
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_size) < 1:
        parser.error("steps, batch-size and eval-size must be positive")
    device = require_gpu()
    results = []
    for mixer in MIXERS:
        results.append(run(mixer, args, device))
        print(results[-1], flush=True)
    _, local, _, unfold = results
    passed = unfold["cache_ratio"] <= 0.35 and all(
        unfold[key] - local[key] >= 0.25 for key in ("summary_acc", "lookup_acc")
    )
    payload = {
        **gpu_metadata(device),
        "steps": args.steps,
        "four_choice": args.four_choice,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "eval_size": args.eval_size,
        "results": results,
        "meets_thresholds": passed,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
