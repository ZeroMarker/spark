"""Toy D: paired overwrite, irrelevant write and delete probes on CUDA."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu


def groups(n, gap, device):
    # Four versions of each table share query, positions and distractors.
    # IDs: keys 0..7, values 8..11, null 12, noise 13..20, query marker 21.
    def random(limit, *dims):
        return torch.randint(limit, dims, device=device)

    keys = torch.rand(n, 8, device=device).argsort(1)
    vals = random(4, n, 8)
    slot = random(8, n, 1)
    other = (slot + 1 + random(7, n, 1)) % 8
    query = keys.gather(1, slot)
    old = vals.gather(1, slot)
    new = (old + 1 + random(3, n, 1)) % 4
    noise = random(8, n, gap + 2) + 13
    inputs = torch.cat(
        (torch.stack((keys, vals + 8), 2).flatten(1), noise, torch.full_like(query, 21), query), 1
    )
    x = inputs[:, None].repeat(1, 4, 1)
    pos = 16 + random(gap + 1, n, 1, 1)
    pos = pos.expand(-1, 4, -1)
    untouched = x.gather(2, pos).squeeze(2)
    writes = torch.cat((untouched[:, :1], query, keys.gather(1, other), query), 1)
    x.scatter_(2, pos, writes.unsqueeze(2))
    unrelated = (vals.gather(1, other) + 1 + random(3, n, 1)) % 4
    content = torch.cat(
        (x.gather(2, pos + 1)[:, 0], 8 + new, 8 + unrelated, torch.full_like(query, 12)), 1
    )
    x.scatter_(2, pos + 1, content.unsqueeze(2))
    return x, torch.cat((old, new, old, torch.full_like(old, 4)), 1)


def run(mixer, gap, args, device):
    device = require_gpu(device)
    torch.manual_seed(args.seed)
    cfg = SparkConfig(
        vocab_size=24,
        max_seq_len=96,
        d_model=64,
        d_ff=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mixer_type=mixer,
        rg_window_size=16,
    )
    model = SparkModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    torch.manual_seed(args.seed + 1)
    for step in range(args.steps):
        x, y = groups(16, gap, device)
        logits = model(x.flatten(0, 1))[0][:, -1, 8:13]
        loss = F.cross_entropy(logits, y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        torch.manual_seed(args.seed + 2)
        x, y = groups(2048, gap, device)
        pred = torch.cat(
            [model(t)[0][:, -1, 8:13].argmax(1) for t in x.flatten(0, 1).split(128)]
        ).view_as(y)
        hit = pred == y
        row = {
            "mixer": mixer,
            "gap": gap,
            "hits": hit.sum(0).tolist(),
            "both_correct": (hit[:, 0] & hit[:, 1]).sum().item(),
            "changed_irrelevant": (pred[:, 0] != pred[:, 2]).sum().item(),
            "false_delete": (pred[:, :3] == 4).sum().item(),
        }
        row["passed"] = row["both_correct"] >= 0.9 * len(y) and row[
            "changed_irrelevant"
        ] <= 0.05 * len(y)
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--output-json", type=Path, default=Path("toy_memory_update.json"))
    args = parser.parse_args()
    device = require_gpu()
    rows = []
    for gap in (48, 8, 0):
        for mixer in ("gqa", "gqa_sliding_window"):
            row = run(mixer, gap, args, device)
            print(row, flush=True)
            rows.append(row)
        if rows[-2]["passed"]:
            break
    report = {
        **gpu_metadata(device),
        "seed": args.seed,
        "steps": args.steps,
        "groups_per_step": 16,
        "test_groups": 2048,
        "conditions": ["original", "target", "unrelated", "deleted"],
        "results": rows,
    }
    args.output_json.parent.mkdir(exist_ok=True, parents=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
