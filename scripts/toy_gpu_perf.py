"""P0/P1/P3/P5: GPU inference profiling on the A++ checkpoints."""

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from scripts.toy_hard_exit import datasets
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu


def compact(model, tokens):
    """A++ only, no KV cache. Drop whole sequences, preserving token history."""
    stack = model.backbone
    x = model.embed_tokens(tokens)
    positions = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
    cos, sin = model.rope(positions)
    for block in stack.prelude:
        x = block(x, cos, sin)[0]
    active = torch.arange(len(x), device=x.device)
    out = torch.zeros_like(x)
    remain = torch.ones_like(x[..., :1])
    history = [x]
    sizes = []
    for i in range(stack.loop_steps):
        sizes.append(len(active))
        h = x + stack.step_embed[i]
        for block in stack.core:
            h = block(h, cos[: len(active)], sin[: len(active)])[0]
        x = stack.iter_attnres[i].aggregate(h, history)[0]
        if i == stack.loop_steps - 1:
            out.index_add_(0, active, remain * x)
            break
        gate = stack.halt_proj(stack.halt_norm(x)).sigmoid()
        mass = remain * gate
        remain = remain * (1 - gate)
        done = (1 - remain >= model.config.halt_threshold).all(dim=1, keepdim=True)
        out.index_add_(0, active, (mass + done * remain) * x)
        keep = torch.where(~done.flatten())[0]
        if not len(keep):
            break
        active = active.index_select(0, keep)
        remain = remain.index_select(0, keep)
        history = [t.index_select(0, keep) for t in [*history, x]]
        x = history[-1]
    for block in stack.coda:
        out = block(out, cos, sin)[0]
    return model.lm_head(model.final_norm(out)), sizes


def profile(fn, x):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn(x)
        torch.cuda.synchronize()
    events = prof.events()
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    gpu = Counter()
    for e in kernels:
        gpu[e.name[:140]] += e.time_range.elapsed_us() / 5
    # Union of device event intervals in the trace, excluding overlapping ranges.
    end = busy = 0.0
    for e in sorted(kernels, key=lambda e: e.time_range.start):
        busy += max(0.0, e.time_range.end - max(end, e.time_range.start))
        end = max(end, e.time_range.end)
    span = end - min((e.time_range.start for e in kernels), default=0.0)
    sync = [e for e in events if "synchronize" in e.name.lower()]
    return {
        "gpu_events_per_call": len(kernels) / 5,
        "trace_active_fraction": busy / span if span else None,
        "gpu_us_sum": sum(gpu.values()),
        "top_gpu_us": gpu.most_common(6),
        "syncs_per_call": len(sync) / 5,
        "sync_cpu_us": sum(e.self_cpu_time_total for e in sync) / 5,
        "top_cpu_us": sorted(
            [
                (e.key, e.self_cpu_time_total / 5)
                for e in prof.key_averages()
                if e.device_type == torch.autograd.DeviceType.CPU
            ],
            key=lambda t: -t[1],
        )[:6],
    }


def time_call(fn, batch):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn(batch)
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6, result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("gpu_perf.json"))
    args = parser.parse_args()
    device = require_gpu()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    report = {
        **gpu_metadata(device),
        "dtype": "fp32",
        "warmup": 30,
        "timed": 200,
        "samples": 2048,
        "threshold": 0.9,
        "rows": [],
        "profiles": {},
    }
    model = None
    for seed in (42, 43, 44):
        path = Path("checkpoints") / ("toy_a_plus" + ("" if seed == 42 else f"_{seed}") + ".pt")
        saved = torch.load(path, map_location=device, weights_only=True)
        assert saved["seed"] == seed and saved["steps"] == 2500
        if model is None:
            model = SparkModel(SparkConfig(**saved["config"])).to(device).eval()
            model.config.halt_threshold = 0.9
            compiled = torch.compile(model, fullgraph=True, dynamic=False)
        model.load_state_dict(saved["model"])
        x, questions = datasets(seed + 2, device)["mixed"]
        for b in (1, 8, 32):
            chunks = x.split(b)
            for mode in ("fixed", "compiled", "batch_exit", "compact"):
                model.config.halt_early_exit = mode == "batch_exit"
                fn = {
                    "fixed": model,
                    "compiled": compiled,
                    "batch_exit": model,
                    "compact": lambda t, net=model: compact(net, t),
                }[mode]
                row = {"seed": seed, "batch": b, "mode": mode}
                if mode == "compiled":
                    row["first_ms"], _ = time_call(fn, chunks[0])
                for i in range(30):
                    fn(chunks[i % len(chunks)])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for i in range(200):
                    elapsed, _ = time_call(fn, chunks[i % len(chunks)])
                    times.append(elapsed)
                row.update(
                    median_ms=statistics.median(times),
                    p95_ms=sorted(times)[189],
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    tokens_s=200 * b * x.size(1) * 1000 / sum(times),
                )
                # Evaluate every input once, separate from timing.
                pred = []
                work = 0
                for j, t in enumerate(chunks):
                    answer = fn(t)
                    logits = answer[0]
                    if mode == "compact":
                        work += sum(answer[1])
                    else:
                        work += b * model.backbone.last_metrics["halt_probs"].size(-1)
                    pred.append(logits.argmax(-1))
                    if j == 0 and mode == "compiled":
                        torch.testing.assert_close(logits, model(t)[0], atol=2e-4, rtol=2e-4)
                    if j == 0 and mode == "compact":
                        model.config.halt_early_exit = True
                        ref = torch.cat([model(single)[0] for single in t.split(1)])
                        torch.testing.assert_close(logits, ref, atol=2e-4, rtol=2e-4)
                pred = torch.cat(pred)
                row["hits"] = {k: (pred[:, p] == y).sum().item() for k, (p, y) in questions.items()}
                row["sequence_steps"] = work / len(x)
                if mode == "fixed":
                    reference = pred
                if mode == "compiled":
                    row["query_mismatches"] = sum(
                        (reference[:, p] != pred[:, p]).sum().item() for p, _ in questions.values()
                    )
                if seed == 42 and b in (1, 32):
                    report["profiles"][f"{mode}_{b}"] = profile(fn, chunks[0])
                row["weights_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                report["rows"].append(row)
                print(seed, b, mode, row["median_ms"], row["hits"], flush=True)
                args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
