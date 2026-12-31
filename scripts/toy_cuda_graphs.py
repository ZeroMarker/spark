"""P2/P4: compare eager and CUDA graph inference on fixed four-round A++ weights."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from scripts.toy_gpu_perf import time_call
from scripts.toy_hard_exit import BATCHES, TIMED, WARMUP, N, datasets
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import gpu_metadata, require_gpu


class GraphForward:
    """Capture one model, precision and shape. Rebuild after changing weights."""

    def __init__(self, model, example):
        device = require_gpu(example.device)
        if model.training or model.config.halt_early_exit:
            raise ValueError("Only fixed-depth inference can be captured")
        self.tokens = example.clone()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                model(self.tokens)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits = model(self.tokens)[0]

    def __call__(self, tokens):
        if (
            tokens.shape != self.tokens.shape
            or tokens.dtype != self.tokens.dtype
            or tokens.device != self.tokens.device
        ):
            raise ValueError("Graph input must match captured shape, dtype and device")
        self.tokens.copy_(tokens)
        self.graph.replay()
        # Do not return a view into memory overwritten by subsequent replays.
        return self.logits.clone()


def timing(fn, chunks):
    for i in range(WARMUP):
        fn(chunks[i % len(chunks)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = [time_call(fn, chunks[i % len(chunks)])[0] for i in range(TIMED)]
    return {
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[int(0.95 * TIMED) - 1],
        "tokens_s": TIMED * chunks[0].numel() * 1000 / sum(times),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def compare(model, chunks, questions, dtype, reference):
    def eager(x):
        return model(x)[0]

    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype, cache_enabled=False):
        eager_stats = timing(eager, chunks)
        torch.cuda.synchronize()
        start = time.perf_counter()
        replay = GraphForward(model, chunks[0])
        torch.cuda.synchronize()
        setup_ms = (time.perf_counter() - start) * 1000
        graph_stats = timing(replay, chunks)
        # Alternate distinct batches and verify every logit, including retained outputs.
        first = replay(chunks[0])
        replay(chunks[1])
        torch.testing.assert_close(first, eager(chunks[0]), rtol=1e-5, atol=1e-5)
        try:
            replay(chunks[0][:, :-1])
        except ValueError:
            pass
        else:
            raise AssertionError("Graph accepted an invalid shape")
        predictions = []
        errors = []
        for x in chunks:
            expected = eager(x)
            actual = replay(x)
            errors.append((expected.float() - actual.float()).abs().amax())
            predictions.append(actual.argmax(-1))
        max_error = torch.stack(errors).amax().item()
        if not max_error <= 1e-5:
            raise RuntimeError(f"Graph mismatch or nonfinite logits: {max_error}")
        pred = torch.cat(predictions)
    if reference is None:
        reference = pred
    return {
        "eager": eager_stats,
        "graph": graph_stats,
        "setup_ms": setup_ms,
        "max_graph_error": max_error,
        "hits": {q: (pred[:, p] == y).sum().item() for q, (p, y) in questions.items()},
        "changed_vs_fp32": {
            q: (pred[:, p] != reference[:, p]).sum().item() for q, (p, _) in questions.items()
        },
    }, reference


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("cuda_graphs.json"))
    args = parser.parse_args()
    device = require_gpu()
    torch.set_float32_matmul_precision("highest")
    args.output_json.parent.mkdir(exist_ok=True, parents=True)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    precisions = {"fp32": torch.float32, "fp16": torch.float16}
    if native_bf16:
        precisions["bf16"] = torch.bfloat16
    report = {
        **gpu_metadata(device),
        "native_bf16": native_bf16,
        "samples": N,
        "warmup": WARMUP,
        "timed": TIMED,
        "rounds": 4,
        "rows": [],
    }
    for seed in (42, 43, 44):
        path = Path("checkpoints") / ("toy_a_plus" + ("" if seed == 42 else f"_{seed}") + ".pt")
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved["seed"] != seed or saved["steps"] != 2500:
            raise ValueError("Unexpected A++ checkpoint")
        model = SparkModel(SparkConfig(**saved["config"])).to(device).eval()
        model.load_state_dict(saved["model"])
        model.config.halt_early_exit = False
        x, questions = datasets(seed + 2, device)["mixed"]
        for b in BATCHES:
            chunks = x.split(b)
            reference = None
            for label, dtype in precisions.items():
                row, reference = compare(model, chunks, questions, dtype, reference)
                row.update(
                    seed=seed,
                    batch=b,
                    precision=label,
                    weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                report["rows"].append(row)
                print(seed, b, label, row["graph"]["median_ms"], row["hits"], flush=True)
                args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
