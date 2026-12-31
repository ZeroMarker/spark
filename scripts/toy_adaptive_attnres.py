"""Toy Lab: Adaptive Halting + Cross-Iteration AttnRes (recurrence x residual).

Self-contained variable-difficulty synthetic reasoning benchmark supporting:
  - 2x2 orthogonal ablation:
      1. unrolled + standard
      2. unrolled + block_attnres
      3. adaptive_looped + standard
      4. adaptive_looped + block_attnres
  - Hyperparameter sweep over (halt_ponder_weight, halt_prior_p)
  - Periodic trajectory logging and JSON export for Colab plotting

Each sequence contains:
  - A random lookup table of K key->value pairs (tokens in [0, K-1])
  - An EASY query (1-hop lookup: table[q])
  - A HARD query (3-hop pointer chase: table[table[table[q]]])

Usage:
    uv run python scripts/toy_adaptive_attnres.py --mode ablation --steps 1500
    uv run python scripts/toy_adaptive_attnres.py --mode sweep --steps 1200 --output-json sweep.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu

SEP_EASY = 16
SEP_HARD = 17
VOCAB_SIZE = 24
TABLE_SIZE = 8


def generate_batch(
    batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Generate synthetic sequences with both 1-hop (easy) and 3-hop (hard) queries."""
    table = torch.randint(0, TABLE_SIZE, (batch_size, TABLE_SIZE), device=device)

    keys = torch.arange(TABLE_SIZE, device=device).unsqueeze(0).expand(batch_size, -1)
    pairs = torch.stack([keys, table], dim=-1).reshape(batch_size, 2 * TABLE_SIZE)

    q_easy = torch.randint(0, TABLE_SIZE, (batch_size, 1), device=device)
    ans_easy = table.gather(1, q_easy)

    q_hard = torch.randint(0, TABLE_SIZE, (batch_size, 1), device=device)
    h1 = table.gather(1, q_hard)
    h2 = table.gather(1, h1)
    ans_hard = table.gather(1, h2)

    sep_e = torch.full((batch_size, 1), SEP_EASY, device=device, dtype=torch.long)
    sep_h = torch.full((batch_size, 1), SEP_HARD, device=device, dtype=torch.long)

    seq = torch.cat([pairs, sep_e, q_easy, ans_easy, sep_h, q_hard, ans_hard], dim=1)
    inputs = seq[:, :-1].contiguous()
    targets = torch.full_like(inputs, -100)

    easy_pos = 2 * TABLE_SIZE + 1  # position of q_easy -> predicts ans_easy
    hard_pos = 2 * TABLE_SIZE + 4  # position of q_hard -> predicts ans_hard
    targets[:, easy_pos] = ans_easy.squeeze(-1)
    targets[:, hard_pos] = ans_hard.squeeze(-1)
    return inputs, targets, easy_pos, hard_pos


@dataclass
class EvalSnapshot:
    step: int
    train_loss: float
    step_cost_weight: float
    easy_acc: float
    hard_acc: float
    easy_steps: float | None
    hard_steps: float | None
    iter_attn_mean: list[float] | None


@dataclass
class RunResult:
    name: str
    params: int
    effective_layers: int
    elapsed_sec: float
    init_loss: float
    final_loss: float
    easy_acc: float
    hard_acc: float
    easy_steps: float | None
    hard_steps: float | None
    iter_attn_mean: list[float] | None
    halt_ponder_weight: float
    halt_prior_p: float
    history: list[EvalSnapshot]


def _evaluate(
    model: SparkModel,
    eval_batch_size: int,
    device: torch.device,
    use_amp: bool,
    step: int,
    train_loss: float,
) -> EvalSnapshot:
    was_training = model.training
    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )
    with torch.no_grad(), amp_ctx:
        inputs, targets, easy_pos, hard_pos = generate_batch(eval_batch_size, device)
        logits, _, _ = model(inputs, targets=targets)
        assert logits is not None
        preds = logits.argmax(dim=-1)
        easy_acc = float((preds[:, easy_pos] == targets[:, easy_pos]).float().mean().item())
        hard_acc = float((preds[:, hard_pos] == targets[:, hard_pos]).float().mean().item())

        metrics = getattr(model.backbone, "last_metrics", {})
        easy_steps = None
        hard_steps = None
        iter_attn_mean = None
        if "expected_steps" in metrics:
            exp_steps = metrics["expected_steps"]
            easy_steps = float(exp_steps[:, easy_pos].mean().item())
            hard_steps = float(exp_steps[:, hard_pos].mean().item())
        if "last_iter_attn_weights" in metrics:
            w = metrics["last_iter_attn_weights"][:, :, hard_pos].mean(dim=1)
            iter_attn_mean = [round(float(v), 4) for v in w.tolist()]

    if was_training:
        model.train()

    return EvalSnapshot(
        step=step,
        train_loss=train_loss,
        step_cost_weight=float(getattr(model.backbone, "step_cost_weight", 0.0)),
        easy_acc=easy_acc,
        hard_acc=hard_acc,
        easy_steps=easy_steps,
        hard_steps=hard_steps,
        iter_attn_mean=iter_attn_mean,
    )


def scheduled_step_cost(step: int, target: float, delay: int, warmup: int) -> float:
    """One-based updates. Hold at zero, ramp to target, then stay there."""
    if delay < 0 or warmup < 0:
        raise ValueError("Step cost delay and warmup must be non-negative")
    if step <= delay:
        return 0.0
    if warmup == 0 or step >= delay + warmup:
        return target
    return target * ((step - delay) / warmup)


def run_experiment(
    name: str,
    cfg: SparkConfig,
    steps: int,
    batch_size: int,
    lr: float,
    eval_every: int,
    eval_batch_size: int,
    seed: int,
    device: torch.device,
    use_compile: bool = False,
    step_cost_delay: int = 0,
    step_cost_warmup: int = 0,
    checkpoint: Path | None = None,
) -> RunResult:
    device = require_gpu(device)
    torch.manual_seed(seed)
    model = SparkModel(cfg).to(device)
    train_model: torch.nn.Module = (
        torch.compile(model) if (use_compile and device.type == "cuda") else model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    t0 = time.perf_counter()
    init_loss = 0.0
    final_loss = 0.0
    history: list[EvalSnapshot] = []

    for step in range(1, steps + 1):
        if cfg.recurrence_type == "adaptive_looped":
            weight = scheduled_step_cost(
                step, cfg.halt_step_cost_weight, step_cost_delay, step_cost_warmup
            )
            model.backbone.step_cost_weight.fill_(weight)
        inputs, targets, _, _ = generate_batch(batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            _, loss, _ = train_model(inputs, targets=targets)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        val = float(loss.item())
        if step == 1:
            init_loss = val
        final_loss = val

        if step == 1 or step % eval_every == 0 or step == steps:
            snap = _evaluate(model, eval_batch_size, device, use_amp, step=step, train_loss=val)
            history.append(snap)
            if (
                (step_cost_delay or step_cost_warmup)
                and snap.hard_steps is not None
                and snap.easy_steps is not None
            ):
                print(
                    f"{name} step {step}/{steps} cost={snap.step_cost_weight:.5f} "
                    f"easy={snap.easy_acc:.2%} hard={snap.hard_acc:.2%} "
                    f"gap={snap.hard_steps - snap.easy_steps:+.3f}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "config": asdict(cfg), "seed": seed, "steps": steps},
            checkpoint,
        )
    last = history[-1]
    return RunResult(
        name=name,
        params=model.num_parameters(non_embedding=True),
        effective_layers=cfg.effective_layers,
        elapsed_sec=round(elapsed, 2),
        init_loss=init_loss,
        final_loss=final_loss,
        easy_acc=last.easy_acc,
        hard_acc=last.hard_acc,
        easy_steps=last.easy_steps,
        hard_steps=last.hard_steps,
        iter_attn_mean=last.iter_attn_mean,
        halt_ponder_weight=cfg.halt_ponder_weight,
        halt_prior_p=cfg.halt_prior_p,
        history=history,
    )


def build_common_kwargs(d_model: int, d_ff: int) -> dict[str, object]:
    return {
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": 32,
        "d_model": d_model,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": d_ff,
        "attn_backend": "sdpa",
        "use_fused_ce": False,
    }


def build_ablation_configs(
    common: dict[str, object],
    loop_steps: int,
    current_bias: float,
    step_cost_weight: float,
) -> list[tuple[str, SparkConfig]]:
    return [
        (
            "unrolled + standard",
            SparkConfig(
                **common,
                n_layers=3,
                recurrence_type="unrolled",
                residual_type="standard",
            ),
        ),
        (
            "unrolled + block_attnres",
            SparkConfig(
                **common,
                n_layers=3,
                attnres_block_size=1,
                attnres_current_bias=current_bias,
                recurrence_type="unrolled",
                residual_type="block_attnres",
            ),
        ),
        (
            "adaptive_looped + standard",
            SparkConfig(
                **common,
                recurrence_type="adaptive_looped",
                residual_type="standard",
                prelude_layers=1,
                core_layers=1,
                loop_steps=loop_steps,
                coda_layers=1,
                halt_ponder_weight=0.01,
                halt_step_cost_weight=step_cost_weight,
                halt_prior_p=0.5,
            ),
        ),
        (
            "adaptive_looped + block_attnres",
            SparkConfig(
                **common,
                recurrence_type="adaptive_looped",
                residual_type="block_attnres",
                attnres_current_bias=current_bias,
                prelude_layers=1,
                core_layers=1,
                loop_steps=loop_steps,
                coda_layers=1,
                halt_ponder_weight=0.01,
                halt_step_cost_weight=step_cost_weight,
                halt_prior_p=0.5,
            ),
        ),
    ]


def build_sweep_configs(
    common: dict[str, object],
    loop_steps: int,
    ponder_weights: list[float],
    prior_ps: list[float],
    current_bias: float,
    step_cost_weight: float,
) -> list[tuple[str, SparkConfig]]:
    configs: list[tuple[str, SparkConfig]] = []
    for pw in ponder_weights:
        for pp in prior_ps:
            label = f"attnres(w={pw:g}, p={pp:g})"
            configs.append(
                (
                    label,
                    SparkConfig(
                        **common,
                        recurrence_type="adaptive_looped",
                        residual_type="block_attnres",
                        attnres_current_bias=current_bias,
                        prelude_layers=1,
                        core_layers=1,
                        loop_steps=loop_steps,
                        coda_layers=1,
                        halt_ponder_weight=pw,
                        halt_step_cost_weight=step_cost_weight,
                        halt_prior_p=pp,
                    ),
                )
            )
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Toy Lab: Adaptive Halting + AttnRes")
    parser.add_argument(
        "--mode", choices=["ablation", "sweep", "all"], default="ablation"
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--loop-steps", type=int, default=4)
    parser.add_argument("--current-bias", type=float, default=2.0)
    parser.add_argument("--step-cost-weight", type=float, default=0.01)
    parser.add_argument("--step-cost-delay", type=int, default=0, help="Initial zero-cost steps")
    parser.add_argument("--step-cost-warmup", type=int, default=0, help="Linear ramp steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--ponder-weights",
        type=str,
        default="0.002,0.01,0.05",
        help="Comma-separated halt_ponder_weight values for sweep mode.",
    )
    parser.add_argument(
        "--prior-ps",
        type=str,
        default="0.35,0.5,0.65",
        help="Comma-separated halt_prior_p values for sweep mode.",
    )
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()
    if args.step_cost_delay < 0 or args.step_cost_warmup < 0:
        parser.error("Step cost delay and warmup must be non-negative")

    device = require_gpu()
    common = build_common_kwargs(d_model=args.d_model, d_ff=args.d_ff)

    jobs: list[tuple[str, SparkConfig]] = []
    if args.mode in ("ablation", "all"):
        jobs.extend(
            build_ablation_configs(
                common,
                loop_steps=args.loop_steps,
                current_bias=args.current_bias,
                step_cost_weight=args.step_cost_weight,
            )
        )
    if args.mode in ("sweep", "all"):
        pws = [float(v.strip()) for v in args.ponder_weights.split(",") if v.strip()]
        pps = [float(v.strip()) for v in args.prior_ps.split(",") if v.strip()]
        jobs.extend(
            build_sweep_configs(
                common,
                args.loop_steps,
                pws,
                pps,
                current_bias=args.current_bias,
                step_cost_weight=args.step_cost_weight,
            )
        )

    print(
        f"Device: {device} | Mode: {args.mode} | Steps: {args.steps} | "
        f"Batch: {args.batch_size} | d_model: {args.d_model} | loop_steps: {args.loop_steps}"
    )
    print("-" * 112)
    header = (
        f"{'Variant':<32} {'Params':>8} {'EffL':>4} {'Time':>6} {'Loss':>13} "
        f"{'EasyAcc':>8} {'HardAcc':>8} {'Steps(E/H)':>12}"
    )
    print(header)
    print("-" * 112)

    results: list[RunResult] = []
    for name, cfg in jobs:
        res = run_experiment(
            name=name,
            cfg=cfg,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            eval_every=args.eval_every,
            eval_batch_size=args.eval_batch_size,
            seed=args.seed,
            device=device,
            use_compile=args.compile,
            step_cost_delay=args.step_cost_delay,
            step_cost_warmup=args.step_cost_warmup,
        )
        results.append(res)
        steps_str = (
            f"{res.easy_steps:.2f}/{res.hard_steps:.2f}"
            if (res.easy_steps is not None and res.hard_steps is not None)
            else "   n/a"
        )
        print(
            f"{res.name:<32} {res.params:>8,d} {res.effective_layers:>4d} "
            f"{res.elapsed_sec:>5.1f}s "
            f"{res.init_loss:>5.2f}->{res.final_loss:<5.2f} "
            f"{res.easy_acc:>7.1%} {res.hard_acc:>7.1%} {steps_str:>12}"
        )
        if res.iter_attn_mean is not None:
            print(f"    -> Last-step Cross-Iter AttnRes weights (hard query): {res.iter_attn_mean}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                **gpu_metadata(device),
                "mode": args.mode,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "d_model": args.d_model,
                "d_ff": args.d_ff,
                "loop_steps": args.loop_steps,
                "seed": args.seed,
                "lr": args.lr,
                "eval_every": args.eval_every,
                "eval_batch_size": args.eval_batch_size,
                "current_bias": args.current_bias,
                "step_cost_weight": args.step_cost_weight,
                "step_cost_delay": args.step_cost_delay,
                "step_cost_warmup": args.step_cost_warmup,
            },
            "results": [asdict(r) for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
