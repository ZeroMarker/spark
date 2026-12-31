"""P6/P7: paired Triton, CUDA Graph and model-size ablation on CUDA."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from scripts.toy_cuda_graphs import GraphForward, timing
from scripts.toy_hard_exit import BATCHES, TIMED, WARMUP, N, datasets
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu
from spark.modules.recurrence.unrolled import TransformerBlock


def make_model(size, seed, device):
    device = require_gpu(device)
    torch.manual_seed(seed)
    if size == "toy":
        path = Path("checkpoints") / ("toy_a_plus" + ("" if seed == 42 else f"_{seed}") + ".pt")
        saved = torch.load(path, weights_only=True, map_location=device)
        assert saved["seed"] == seed and saved["steps"] == 2500
        cfg = SparkConfig(**saved["config"])
        cfg.halt_early_exit = False
        x, questions = datasets(seed + 2, device)["mixed"]
    else:
        # Match Lab 0's tied 49,152-token vocabulary and full logit projection.
        d, layers, heads, kv, ff = {
            "10M": (160, 8, 5, 1, 448),
            "50M": (512, 9, 8, 2, 1408),
            "100M": (768, 12, 12, 4, 2048),
        }[size]
        cfg = SparkConfig(d_model=d, n_layers=layers, n_heads=heads, n_kv_heads=kv, d_ff=ff)
        x = torch.randint(cfg.vocab_size, (N, 21), device=device)
        questions = {}
    with torch.device(device):
        model = SparkModel(cfg)
    if size == "toy":
        model.load_state_dict(saved["model"])
    return model.eval(), x, questions


def set_fusion(model, enabled):
    from spark.modules.fused_inference import FusedInferenceBlock

    for layer in list(model.backbone.modules()):
        if isinstance(layer, nn.ModuleList):
            for i, block in enumerate(layer):
                if enabled and isinstance(block, TransformerBlock):
                    layer[i] = FusedInferenceBlock(block).eval()
                elif not enabled and isinstance(block, FusedInferenceBlock):
                    layer[i] = block.block
    count = sum(isinstance(m, FusedInferenceBlock) for m in model.modules())
    if bool(count) != enabled:
        raise RuntimeError("Unexpected fusion state")
    return count


def benchmark(model, chunks, questions, fused):
    require_gpu(chunks[0].device)

    def eager(x):
        return model(x)[0]

    torch.cuda.synchronize()
    start = time.perf_counter()
    eager(chunks[0])
    torch.cuda.synchronize()
    first_ms = (time.perf_counter() - start) * 1000
    eager_stats = timing(eager, chunks)
    start = time.perf_counter()
    graph = GraphForward(model, chunks[0])
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - start) * 1000
    graph_stats = timing(graph, chunks)
    errors = []
    mismatches = 0
    for x in chunks[:2]:
        actual = graph(x)
        expected = eager(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        if fused:
            set_fusion(model, False)
            reference = eager(x)
            set_fusion(model, True)
        else:
            reference = expected
        torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-4)
        errors.append((actual - reference).abs().max().item())
        mismatches += (actual.argmax(-1) != reference.argmax(-1)).sum().item()
    result = {
        "first_ms": first_ms,
        "setup_ms": setup_ms,
        "eager": eager_stats,
        "graph": graph_stats,
        "max_abs_error": max(errors),
        "top1_changes": mismatches,
    }
    if questions:
        pred = torch.cat([graph(t).argmax(-1) for t in chunks])
        result["hits"] = {q: (pred[:, p] == y).sum().item() for q, (p, y) in questions.items()}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("triton_scale.json"))
    args = parser.parse_args()
    device = require_gpu()
    import triton

    torch.set_float32_matmul_precision("highest")
    args.output_json.parent.mkdir(exist_ok=True, parents=True)
    report = {
        **gpu_metadata(device),
        "triton": triton.__version__,
        "dtype": "fp32",
        "length": 21,
        "samples": N,
        "logit_checks_per_batch_size": 2,
        "warmup": WARMUP,
        "timed": TIMED,
        "configs": {},
        "rows": [],
    }
    for size in ("toy", "10M", "50M", "100M"):
        for seed in (42, 43, 44):
            model, x, questions = make_model(size, seed, device)
            report["configs"][size] = {
                "config": model.config.to_dict(),
                "params": model.num_parameters(),
                "non_embedding": model.num_parameters(non_embedding=True),
            }
            for batch in BATCHES:
                chunks = x.split(batch)
                row = {
                    "size": size,
                    "seed": seed,
                    "batch": batch,
                    "order": ["torch", "triton"]
                    if (seed + BATCHES.index(batch)) % 2 == 0
                    else ["triton", "torch"],
                }
                for name in row["order"]:
                    count = set_fusion(model, name == "triton")
                    row[name] = benchmark(model, chunks, questions, name == "triton")
                    row[name]["fused_blocks"] = count
                report["rows"].append(row)
                print(size, seed, batch, row["triton"]["graph"]["median_ms"], flush=True)
                args.output_json.write_text(json.dumps(report, indent=2) + "\n")
            del model


if __name__ == "__main__":
    main()
