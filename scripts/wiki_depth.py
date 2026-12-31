"""Three-pass self-distillation, prefix routing and cold-cache storage tests."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.dense_pilot import train
from scripts.wiki_compare import load_corpus
from spark.experiment import gpu_metadata, require_gpu


@contextmanager
def shallow(stack):
    order = stack.execution_order
    start = stack.core_start + (stack.steps - 1) * stack.core_size
    stack.execution_order = order[:start] + order[start + stack.core_size :]
    try:
        yield
    finally:
        stack.execution_order = order


def depth_loss(model, batch, logits):
    require_gpu(batch.device)
    teacher = logits[:, 15::16].detach().float().softmax(-1)
    with shallow(model.backbone):
        student = model(batch[:, :-1])[0][:, 15::16].float()
    return 0.5 * F.kl_div(student.log_softmax(-1), teacher, reduction="none").sum(-1).mean()


def features(a, b):
    a, b = a.float(), b.float()
    sim = F.cosine_similarity(a, b, dim=-1)
    shift = (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)
    return torch.stack(
        [
            sim.mean(),
            sim.std(),
            shift.mean(),
            shift.std(),
            b.norm(dim=-1).mean(),
            b.std(dim=1).mean(),
        ]
    )


def suffix(logits, w):
    return F.cross_entropy(logits[:, 63:].float().flatten(0, 1), w[:, 64:].flatten())


@torch.no_grad()
def fit_gate(model, calibration):
    require_gpu(calibration.device)
    stack = model.backbone
    x, y = [], []

    def record(a, b):
        x.append(features(a, b))
        return x[-1][0]

    for w in calibration:
        stack.exit_scorer = record
        stack.exit_threshold = 2.0
        full = suffix(model(w[:, :-1])[0], w)
        stack.exit_scorer = stack.exit_threshold = None
        with shallow(stack):
            short = suffix(model(w[:, :-1])[0], w)
        y.append(full - short)
    x, y = torch.stack(x), torch.stack(y)
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / scale
    ridge = 10.0
    with torch.autocast("cuda", enabled=False):
        weights = torch.linalg.solve(
            z.T @ z + ridge * torch.eye(z.size(1), device=z.device), z.T @ (y - y.mean())
        )
        threshold = (z @ weights).median().item()

    def score(a, b):
        return ((features(a, b) - mean) / scale) @ weights

    return score, {
        "weights": weights.tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "threshold": threshold,
        "cosine_threshold": x[:, 0].median().item(),
        "ridge": ridge,
        "targets": y.tolist(),
    }


@torch.no_grad()
def evaluate_gate(model, valid, calibration):
    device = require_gpu(valid.device)
    stack = model.backbone
    scorer, fit = fit_gate(model, calibration)
    results = {}
    from contextlib import nullcontext

    for mode in ("full", "three", "cosine", "learned"):
        with shallow(stack) if mode == "three" else nullcontext():
            stack.exit_scorer = scorer if mode == "learned" else None
            stack.exit_threshold = {
                "learned": fit["threshold"],
                "cosine": fit["cosine_threshold"],
            }.get(mode)
            for w in valid[:5]:
                model(w[:, :-1])
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for w in valid:
                model(w[:, :-1])
            torch.cuda.synchronize(device)
            ms = 1000 * (time.perf_counter() - start) / len(valid)
            choices = []
            losses = []
            for w in valid:
                losses.append(suffix(model(w[:, :-1])[0], w))
                if stack.exit_threshold is not None:
                    choices.append(stack.exited)
            results[mode] = {"ms": ms, "choices": choices, "nats": torch.stack(losses).tolist()}
            stack.exit_threshold = stack.exit_scorer = None
    return {"fit": fit, "paths": results}


def pack(t):
    scale = (t.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-6).half()
    return (t / scale).round().clamp(-127, 127).to(torch.int8), scale


@torch.no_grad()
def cache_test(model, valid):
    device = require_gpu(valid.device)
    out = {}
    for w in valid[:16]:
        _, _, cache = model(w[:, :2047], use_cache=True)
        query = w[:, 2047:2048]
        for mode in ("fp16", "int8"):
            stored = [pack(t) for pair in cache for t in pair] if mode == "int8" else cache

            def call(mode=mode, stored=stored, query=query):
                if mode == "int8":
                    values = [q * s for q, s in stored]
                    state = list(zip(values[::2], values[1::2], strict=True))
                else:
                    state = stored
                return model(query, kv_caches=state)[0].float()

            for _ in range(3):
                logits = call()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(10):
                call()
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - start) * 100
            if mode == "fp16":
                ref = logits
            out.setdefault(mode, []).append(
                {
                    "ms": ms,
                    "bytes": sum(t.nbytes for pair in stored for t in pair),
                    "delta": (logits - ref).abs().max().item(),
                    "changed": (logits.argmax() != ref.argmax()).item(),
                    "kl": F.kl_div(logits.log_softmax(-1), ref.softmax(-1), reduction="sum").item(),
                }
            )
    return out


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("wiki_depth.json"))
    parser.add_argument("--distill", action="store_true")
    args = parser.parse_args()
    data, valid, count, assets = load_corpus(device, wiki103=True)

    @torch.no_grad()
    def benchmark(model, valid, device):
        require_gpu(device)
        with torch.autocast("cuda", dtype=torch.float16):
            gate = evaluate_gate(model, valid, data[2048:])
            cache = cache_test(model, valid)
        return {"gate": gate, "cache": cache}

    row = train(
        "fp16",
        512,
        42,
        device,
        micro_batch=2,
        accumulation=2,
        variant="mla_looped",
        mla_loops=4,
        kv_rank=128,
        corpus=(data[:2048], valid, count, assets),
        eval_steps=(128, 256, 384),
        decode_benchmark=benchmark,
        depth_loss=depth_loss if args.distill else None,
    )
    row["distill"] = args.distill
    if args.distill:
        row["mfu"] = None
        row["flops_per_token"] = None
    args.output_json.write_text(
        json.dumps({**gpu_metadata(device), "rows": [row]}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
