"""Paired MLA rank / MoE bias trials and fixed-prefix CUDA graph replay."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from scripts.dense_pilot import train
from spark.experiment import gpu_metadata, require_gpu


@torch.no_grad()
def decode(model, valid, device):
    device = require_gpu(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    results = []
    with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = valid[0, :, :-1]
        cache = model(tokens[:, :-1], use_cache=True)[2]
        query = tokens[:, -1:].clone()
        inputs = valid[:8, :, -2:-1]
        modes = ["restore", "absorbed", "shared"] if model.config.mixer_type == "mla" else ["gqa"]

        def forward():
            return model(query, kv_caches=cache, use_cache=True)

        for mode in modes:
            if mode != "gqa":
                for layer in model.backbone.layers:
                    layer.mixer.absorb = mode != "restore"
                    layer.mixer.shared_decode = mode == "shared"
            expected = []
            for item in inputs:
                query.copy_(item)
                logits, _, updated = forward()
                expected.append(logits.float())
            expected = torch.cat(expected)
            if mode == modes[0]:
                reference = expected
            for _ in range(10):
                forward()
            stream.synchronize()

            def measure(fn):
                start = time.perf_counter()
                for _ in range(50):
                    fn()
                stream.synchronize()
                return (time.perf_counter() - start) * 20

            eager_ms = measure(forward)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = forward()
            actual = []
            for item in inputs:
                query.copy_(item)
                graph.replay()
                actual.append(captured[0].float().clone())
            actual = torch.cat(actual)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            for _ in range(10):
                graph.replay()
            stream.synchronize()
            graph_ms = measure(graph.replay)
            results.append(
                {
                    "mode": mode,
                    "prefix": 2047,
                    "queries": len(inputs),
                    "warmup": 10,
                    "repeats": 50,
                    "eager_ms": eager_ms,
                    "graph_ms": graph_ms,
                    "graph_max_error": (actual - expected).abs().max().item(),
                    "max_delta": (expected - reference).abs().max().item(),
                    "changed": (expected.argmax(-1) != reference.argmax(-1)).sum().item(),
                    "cache_bytes": sum(t.nbytes for pair in updated for t in pair),
                }
            )
    stream.synchronize()
    return results


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("architecture_scan.json"))
    parser.add_argument("--suite", choices=["mla", "moe", "both"], default="both")
    args = parser.parse_args()
    rows = []
    report = {**gpu_metadata(device), "rows": rows}
    for seed in (42, 43, 44):
        trials = []
        if args.suite != "moe":
            trials = [("dense", {}), *(("mla", {"kv_rank": rank}) for rank in (128, 192, 256))]
        if args.suite != "mla":
            trials.extend(("moe", {"bias_lr": rate}) for rate in (0.001, 0.05))
        for variant, kwargs in trials:
            gc.collect()
            torch.cuda.empty_cache()
            row = train(
                "bf16",
                32,
                seed,
                device,
                micro_batch=4,
                variant=variant,
                decode_benchmark=decode if variant != "moe" else None,
                **kwargs,
            )
            rows.append(row)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(seed, variant, kwargs, row["after"], flush=True)


if __name__ == "__main__":
    main()
