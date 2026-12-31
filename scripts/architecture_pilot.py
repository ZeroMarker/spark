"""GPU correctness checks and short, equal-token architecture comparisons."""

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from scripts.dense_pilot import train
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu


def verify(device):
    device = require_gpu(device)
    torch.manual_seed(42)
    cfg = SparkConfig(
        vocab_size=128,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        d_ff=256,
        max_seq_len=32,
        mla_rope_dim=16,
        mla_q_lora_rank=64,
        mla_kv_lora_rank=32,
    )
    errors = {}
    with torch.device(device):
        x = torch.randint(128, (1, 16))
        for kind in ["gqa", "mla", "looped"]:
            model = SparkModel(
                replace(cfg, recurrence_type="looped")
                if kind == "looped"
                else replace(cfg, mixer_type=kind)
            )
            with torch.no_grad():
                full = model(x)[0]
                for prefix in [7, 15]:
                    caches = model(x[:, :prefix], use_cache=True)[2]
                    actual = model(x[:, prefix:], kv_caches=caches)[0]
                    torch.testing.assert_close(actual, full[:, prefix:], atol=1e-5, rtol=1e-4)
                    errors[f"{kind}_{prefix}"] = (actual - full[:, prefix:]).abs().max().item()
        copy = SparkModel(replace(cfg, n_layers=16))
        copy.embed_tokens.load_state_dict(model.embed_tokens.state_dict())
        order = model.backbone.execution_order
        for i, index in enumerate(order):
            copy.backbone.layers[i].load_state_dict(model.backbone.layers[index].state_dict())
        y = model(x)[0]
        ref = copy(x)[0]
        torch.testing.assert_close(y, ref)
        y.sum().backward()
        ref.sum().backward()
        for index, layer in enumerate(model.backbone.layers):
            for name, p in layer.named_parameters():
                expected = sum(
                    copy.backbone.layers[i].get_parameter(name).grad
                    for i, k in enumerate(order)
                    if k == index
                )
                torch.testing.assert_close(p.grad, expected, atol=1e-5, rtol=1e-4)
        moe = (
            SparkModel(replace(cfg, ffn_type="deepseek_moe", moe_top_k=3, moe_expert_d_ff=64))
            .backbone.layers[0]
            .ffn
        )
        xx = torch.randn(1, 16, 128)
        moe.bias[:3] = 100
        yy = moe(xx)
        weights = moe.router(xx)[..., :3].softmax(-1)
        ref = moe.shared(xx) + sum(moe.experts[i](xx) * weights[..., i : i + 1] for i in range(3))
        torch.testing.assert_close(yy, ref, atol=1e-5, rtol=1e-4)
        yy.sum().backward()
        assert moe.counts.sum() == 48 and torch.isfinite(moe.router.weight.grad).all()
    return errors


@torch.no_grad()
def decode_check(device):
    """Batch one, fixed prefix. Reuse the same prefix for every timed call."""
    device = require_gpu(device)
    results = {}
    for name in ("gqa", "mla"):
        torch.manual_seed(42)
        with torch.device(device):
            model = SparkModel(SparkConfig(mixer_type=name)).eval()
            tokens = torch.randint(49152, (1, 2048))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, cache = model(tokens[:, :-1], use_cache=True)
            for absorb in [False, True] if name == "mla" else [False]:
                for layer in model.backbone.layers:
                    layer.mixer.absorb = absorb
                for _ in range(10):
                    logits, _, updated = model(tokens[:, -1:], kv_caches=cache, use_cache=True)
                if not absorb:
                    reference = logits.float()
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                for _ in range(50):
                    logits, _, updated = model(tokens[:, -1:], kv_caches=cache, use_cache=True)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                results[name + ("_absorbed" if absorb else "")] = {
                    "seed": 42,
                    "dtype": "bf16",
                    "prefix": 2047,
                    "repeats": 50,
                    "warmup": 10,
                    "mean_ms": elapsed * 1000 / 50,
                    "cache_bytes": sum(t.nbytes for pair in updated for t in pair),
                    "max_logit_delta": (logits.float() - reference).abs().max().item(),
                }
    return results


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("architecture_pilot.json"))
    args = parser.parse_args()
    rows = []
    report = {
        **gpu_metadata(device),
        "cache_errors": verify(device),
        "decode": decode_check(device),
        "rows": rows,
    }
    for variant in ("dense", "u8", "l16", "u16", "mla", "moe"):
        gc.collect()
        torch.cuda.empty_cache()
        row = train("bf16", 32, 42, device, micro_batch=4, variant=variant)
        rows.append(row)
        args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(variant, row["tokens_per_second"], row["after"], flush=True)


if __name__ == "__main__":
    main()
