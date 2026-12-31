"""Toy Lab C: randomized perfect binary trees with shuffled, relabeled edges."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

VARIANTS = ("standard", "block_attnres", "euclidean_tanh", "hyperbolic_mix")
WIDTHS = (24, 32, 48, 64)
DEPTHS = (5, 6)


def generate_batch(batch, depth, device):
    n = (1 << depth) - 1
    rows = torch.arange(batch, device=device)
    # One-based heap indices are private. IDs in the prompt are zero-based.
    ids = torch.rand(batch, n, device=device).argsort(1)
    child = torch.rand(batch, n - 1, device=device).argsort(1) + 2
    edges = torch.stack((ids.gather(1, child // 2 - 1), ids.gather(1, child - 1)), -1)
    u = torch.randint(1, n + 1, (batch,), device=device)
    v = torch.randint(1, n, (batch,), device=device)
    v = v + (v >= u)
    query = torch.stack(
        (ids[rows, u - 1], ids[rows, v - 1], torch.full_like(u, 63), torch.full_like(u, 64)), dim=1
    )
    gap = (u.float().log2().floor() - v.float().log2().floor()).abs().long()
    for _ in range(2 * depth):
        u, v = torch.where(u > v, u // 2, u), torch.where(v > u, v // 2, v)
    return torch.cat((edges.flatten(1), query), 1), ids[rows, u - 1], gap


def predict(model, batch, depth):
    tokens, lca, gap = batch
    logits, _, _ = model(tokens)
    return logits[:, -2, : (1 << depth) - 1], logits[:, -1, 65 : 65 + depth], lca, gap


def run(width, variant, args, device):
    device = require_gpu(device)
    torch.manual_seed(args.seed)
    cfg = SparkConfig(
        vocab_size=71,
        max_seq_len=128,
        d_model=width,
        d_ff=2 * width,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        residual_type=variant,
        attnres_block_size=1,
    )
    model = SparkModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    torch.manual_seed(args.seed + 1)
    for step in range(args.steps):
        depth = DEPTHS[step % 2]
        a, b, lca, gap = predict(model, generate_batch(args.batch_size, depth, device), depth)
        loss = F.cross_entropy(a, lca) + F.cross_entropy(b, gap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval()
    torch.manual_seed(args.seed + 2)
    result = {"width": width, "residual": variant, "params": model.num_parameters()}
    with torch.no_grad():
        for depth in DEPTHS:
            hits = torch.zeros(3, device=device)
            for i in range(0, args.eval_size, args.batch_size):
                batch = generate_batch(min(args.batch_size, args.eval_size - i), depth, device)
                a, b, lca, gap = predict(model, batch, depth)
                correct = a.argmax(1) == lca
                diff = b.argmax(1) == gap
                hits += torch.stack((correct, diff, correct & diff)).sum(1)
            result[str(depth)] = dict(
                zip(("lca", "gap", "joint"), (hits / args.eval_size).tolist(), strict=True)
            )
        if variant == "hyperbolic_mix":
            result["curvatures"] = [
                -F.softplus(m.gamma).item() for m in model.modules() if hasattr(m, "gamma")
            ]
    return result


def root_baseline(seed, batch_size, eval_size, device):
    """Predict the only node absent from the child column on the same evaluation set."""
    device = require_gpu(device)
    torch.manual_seed(seed + 2)
    scores = {}
    for depth in DEPTHS:
        n = (1 << depth) - 1
        hits = torch.zeros((), device=device)
        for start in range(0, eval_size, batch_size):
            size = min(batch_size, eval_size - start)
            tokens, lca, _ = generate_batch(size, depth, device)
            candidates = torch.ones(size, n, device=device)
            root = candidates.scatter_(1, tokens[:, 1:-4:2], 0).argmax(1)
            hits += (root == lca).sum()
        scores[str(depth)] = hits.item() / eval_size
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=Path("toy_tree_lca.json"))
    args = parser.parse_args()
    if args.steps < 2 or min(args.batch_size, args.eval_size) < 1:
        parser.error("Use at least two steps and positive batch and evaluation sizes")
    device = require_gpu()
    results = []
    for width in WIDTHS:
        for variant in VARIANTS:
            result = run(width, variant, args, device)
            print(result, flush=True)
            results.append(result)
    report = {
        **gpu_metadata(device),
        "steps": args.steps,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "eval_size_per_depth": args.eval_size,
        "root_lca": root_baseline(args.seed, args.batch_size, args.eval_size, device),
        "results": results,
    }
    args.output_json.parent.mkdir(exist_ok=True, parents=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
