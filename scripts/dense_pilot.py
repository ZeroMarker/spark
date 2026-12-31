"""CUDA-only Lab 0 training pilot on a continuous text stream."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.request import urlopen

import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

TEXT = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TOKENIZER = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/tokenizer.json"
HASHES = {
    TEXT: "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    TOKENIZER: "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}


def read_asset(url, filename):
    path = Path(filename)
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != HASHES[url]:
        raise ValueError(f"Unexpected content for {url}")
    return raw


def batches(cfg, steps, device):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(read_asset(TOKENIZER, "dense.tok").decode())
    text = read_asset(TEXT, "dense.txt").decode()
    if tok.get_vocab_size() != cfg.vocab_size:
        raise ValueError("Tokenizer vocabulary mismatch")
    split = text.index("\n", len(text) * 9 // 10) + 1
    length = cfg.max_seq_len

    def encode(part):
        return tok.encode(part, add_special_tokens=False).ids

    train = encode(text[:split])
    valid = encode(text[split:])
    if len(train) <= steps * length or len(valid) <= length:
        raise ValueError("Insufficient disjoint data")
    valid = valid[: 1 + (len(valid) - 1) // length * length]
    decoded = tok.decode(valid[1:], skip_special_tokens=False)
    if not text[split:].startswith(tok.decode(valid, skip_special_tokens=False)) or "�" in decoded:
        raise ValueError("Inexact validation byte count")

    def windows(ids):
        return torch.tensor(ids, device=device).unfold(0, length + 1, length).unsqueeze(1)

    return windows(train[: steps * length + 1]), windows(valid), len(decoded.encode())


def train(
    precision,
    steps,
    seed,
    device="cuda",
    *,
    micro_batch=1,
    accumulation=1,
    fused_ce=False,
    compile_blocks=False,
    variant="dense",
    kv_rank=192,
    mla_loops=2,
    step_embedding=False,
    anchor_weight=0.0,
    bias_lr=0.001,
    decode_benchmark=None,
    depth_loss=None,
    corpus=None,
    eval_steps=(),
    balance_mode="aux_loss_free",
):
    device = require_gpu(device)
    if precision not in ("bf16", "fp16") or steps <= 10:
        raise ValueError("Expected bf16/fp16 and more than 10 steps")
    if precision == "bf16" and torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("Native BF16 required")
    meta = gpu_metadata(device)
    peak = {"Tesla T4": 65, "NVIDIA L4": 121}.get(meta["gpu"])
    cfg = SparkConfig.from_yaml("configs/lab0_baseline_100m.yaml")
    if variant in ("u8", "u16"):
        cfg.n_layers = int(variant[1:])
    elif variant == "l16":
        cfg.recurrence_type = "looped"
        cfg.n_layers = 8
    elif variant in ("mla", "mla_looped"):
        if variant == "mla_looped":
            cfg.recurrence_type = "looped"
            if mla_loops not in (2, 4, 8):
                raise ValueError("MLA recurrence must divide the eight core executions")
            cfg.loop_step_embedding = step_embedding
            cfg.loop_anchor = anchor_weight
            cfg.loop_steps = mla_loops
            cfg.core_layers = 8 // mla_loops
            cfg.n_layers = cfg.prelude_layers + cfg.core_layers + cfg.coda_layers
        cfg.mixer_type = "mla"
        cfg.mla_kv_lora_rank = kv_rank
    elif variant == "moe":
        cfg.ffn_type = "deepseek_moe"
        cfg.moe_top_k = 3
        cfg.moe_bias_lr = bias_lr
        cfg.moe_balance_mode = balance_mode
    elif variant != "dense":
        raise ValueError(variant)
    cfg.attn_backend = "sdpa"
    cfg.use_fused_ce = False
    if min(micro_batch, accumulation) < 1:
        raise ValueError("Invalid batch size")
    effective = micro_batch * accumulation
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    torch.manual_seed(seed)
    if corpus is None:
        data, valid, byte_count = batches(cfg, steps * effective, device)
        assets = HASHES
    else:
        data, valid, byte_count, assets = corpus
        if (
            not data.is_cuda
            or not valid.is_cuda
            or data.device != valid.device
            or data.size(0) != steps * effective
        ):
            raise ValueError("Expected matching CUDA data and training budget")
    with torch.device(device):
        model = SparkModel(cfg)
    loads = []
    lr = 0.0003
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=precision == "fp16")

    def objective(batch):
        with torch.autocast("cuda", dtype=dtype):
            logits, loss, _ = model(batch[:, :-1], targets=batch[:, 1:])
            if loss.device != data.device or (
                logits is not None and (logits.dtype != dtype or logits.device != data.device)
            ):
                raise RuntimeError("Unexpected logits device or dtype")
            if model.training and depth_loss is not None:
                penalty = depth_loss(model, batch, logits)
                model.backbone.last_aux_loss = penalty
                loss = loss + penalty
            return loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        nll = (
            torch.stack([objective(batch) for batch in valid]).double().sum().item()
            * cfg.max_seq_len
        )
        model.train()
        return {"nll": nll, "bpb": nll / (math.log(2) * byte_count)}

    before = evaluate()
    losses = []
    aux = []
    curve = []
    eval_seconds = 0.0
    warmup = 10
    cfg.use_fused_ce = fused_ce
    torch.cuda.synchronize(device)
    startup = time.perf_counter()
    if compile_blocks:
        for layer in model.backbone.layers:
            layer.compile(fullgraph=True, dynamic=False)
    for i, group in enumerate(data.squeeze(1).split(effective)):
        if i == warmup:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
        opt.param_groups[0]["lr"] = lr * min(1, (i + 1) / warmup)
        opt.zero_grad(set_to_none=True)
        parts = []
        aux_parts = []
        for batch in group.split(micro_batch):
            loss = objective(batch) / accumulation
            if model.backbone.last_aux_loss is not None:
                aux_parts.append(model.backbone.last_aux_loss.detach() / accumulation)
            parts.append(loss.detach())
            scaler.scale(loss).backward()
        losses.append(torch.stack(parts).sum())
        if aux_parts:
            aux.append(torch.stack(aux_parts).sum())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if variant == "moe":
            loads.append(torch.stack([layer.ffn.counts for layer in model.backbone.layers]))
            for layer in model.backbone.layers:
                layer.ffn.balance()
        if i + 1 in eval_steps and i + 1 < steps:
            torch.cuda.synchronize(device)
            eval_start = time.perf_counter()
            cfg.use_fused_ce = False
            point = evaluate()
            cfg.use_fused_ce = fused_ce
            torch.cuda.synchronize(device)
            if i >= warmup:
                eval_seconds += time.perf_counter() - eval_start
            curve.append({"step": i + 1, **point})
            print(variant, i + 1, point["bpb"], flush=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start - eval_seconds
    mem = torch.cuda.max_memory_allocated(device)
    if opt.state[model.embed_tokens.weight]["step"].item() != steps:
        raise RuntimeError("Skipped optimizer updates")
    cfg.use_fused_ce = False
    after = evaluate()
    decode = decode_benchmark(model.eval(), valid, device) if decode_benchmark else None
    cfg.use_fused_ce = fused_ce
    params = model.num_parameters()
    tps = (steps - warmup) * effective * cfg.max_seq_len / elapsed
    active = params
    if variant == "moe":
        active -= (
            cfg.n_layers
            * (cfg.moe_num_routed - cfg.moe_top_k)
            * 3
            * cfg.d_model
            * cfg.moe_expert_d_ff
        )
    if variant in ("l16", "mla_looped"):
        active += (cfg.effective_layers - cfg.n_layers) * sum(
            p.numel() for p in model.backbone.layers[0].parameters()
        )
    flops = 6 * active + 6 * cfg.effective_layers * cfg.d_model * cfg.max_seq_len
    return dict(
        **meta,
        model=cfg.to_dict(),
        parameters=params,
        variant=variant,
        decode=decode,
        routed_counts=torch.stack(loads).tolist() if loads else None,
        seed=seed,
        precision=precision,
        assets=assets,
        curve=curve,
        aux_penalty=torch.stack(aux).tolist() if aux else None,
        eval_seconds_excluded=eval_seconds,
        steps=steps,
        train_tokens=data.size(0) * cfg.max_seq_len,
        batch_size=effective,
        micro_batch=micro_batch,
        accumulation=accumulation,
        compile_blocks=compile_blocks,
        startup_seconds=start - startup,
        warmup=warmup,
        lr=lr,
        optimizer="fused AdamW",
        betas=[0.9, 0.95],
        weight_decay=0.1,
        clip=1.0,
        train_loss=torch.stack(losses).tolist(),
        valid_tokens=valid.size(0) * cfg.max_seq_len,
        valid_bytes=byte_count,
        before=before,
        after=after,
        timed_seconds=elapsed,
        tokens_per_second=tps,
        peak_allocated_bytes=mem,
        flops_per_token=flops,
        peak_tflops=peak,
        mfu=tps * flops / (peak * 1e12) if peak else None,
    )


def main():
    require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--output-json", type=Path, default=Path("dense_pilot.json"))
    args = parser.parse_args()
    report = train(args.precision, args.steps, args.seed)
    args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
