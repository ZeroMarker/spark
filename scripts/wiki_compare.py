"""Longer equal-token CUDA runs with disjoint WikiText-2 splits."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import torch

from scripts.dense_pilot import HASHES, TOKENIZER, read_asset, train
from spark.experiment import gpu_metadata, require_gpu

BASE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/"
FILES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def load_corpus(device, *, wiki103=False):
    device = require_gpu(device)
    import io

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(read_asset(TOKENIZER, "dense.tok").decode())
    assets = {TOKENIZER: HASHES[TOKENIZER]}

    def encode(split):
        url = BASE + split + "-00000-of-00001.parquet"
        path = Path(f"wiki-{split}.parquet")
        expected = FILES[split]
        large = wiki103 and split == "train"
        if large:
            url = BASE.replace("-2-", "-103-") + "train-00000-of-00002.parquet"
            expected = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
            path = Path("wiki103-train.parquet")
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(url, timeout=90) as response:
                raw = response.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected corpus content")
        assets[url] = expected
        if large:
            rows = []
            chars = 0
            for batch in pq.ParquetFile(io.BytesIO(raw)).iter_batches(
                batch_size=4096, columns=["text"]
            ):
                part = batch.column(0).to_pylist()
                rows.extend(part)
                chars += sum(map(len, part))
                if chars >= 24000000:
                    break
        else:
            rows = pq.read_table(io.BytesIO(raw), columns=["text"])["text"].to_pylist()
        text = "\n".join(rows)
        ids = []
        for start in range(0, len(rows), 512):
            chunk = "\n".join(rows[start : start + 512])
            if start + 512 < len(rows):
                chunk += "\n"
            ids.extend(tok.encode(chunk, add_special_tokens=False).ids)
        if tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Tokenizer roundtrip failed")
        return ids

    def windows(ids):
        return torch.tensor(ids, device=device).unfold(0, 2049, 2048).unsqueeze(1)

    train_ids = encode("train")
    valid = encode("validation")
    length = (len(valid) - 1) // 2048 * 2048
    while length > 0 and tok.decode(valid[1 : 1 + length], skip_special_tokens=False).endswith("�"):
        length -= 2048
    count = 4194304 + 64 * 2048 if wiki103 else 2097152
    if length <= 0 or len(train_ids) < count + 1:
        raise ValueError("Insufficient corpus")
    valid = valid[: 1 + length]
    byte_count = len(tok.decode(valid[1:], skip_special_tokens=False).encode())
    return windows(train_ids[: count + 1]), windows(valid), byte_count, assets


def main():
    device = require_gpu()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=Path("wiki_compare.json"))
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--suite", choices=["all", "attention", "moe"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.precision == "bf16" and torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("Native BF16 required")
    corpus = load_corpus(device)
    rows = []
    report = {**gpu_metadata(device), "rows": rows}
    for variant, balance in [
        ("dense", "aux_loss_free"),
        ("mla", "aux_loss_free"),
        ("mla_looped", "aux_loss_free"),
        ("moe", "aux_loss_free"),
        ("moe", "aux_loss"),
    ]:
        if args.suite != "all" and (variant == "moe") != (args.suite == "moe"):
            continue
        micro = 4 if args.precision == "bf16" else (1 if variant == "moe" else 2)
        gc.collect()
        torch.cuda.empty_cache()
        row = train(
            args.precision,
            256,
            args.seed,
            device,
            micro_batch=micro,
            accumulation=4 // micro,
            variant=variant,
            kv_rank=128,
            bias_lr=0.05 if balance == "aux_loss_free" else 0.0,
            balance_mode=balance,
            corpus=corpus,
            eval_steps=(32, 64, 128, 192),
        )
        if variant == "moe":
            counts = row.pop("routed_counts")
            if not all(sum(layer) == 24576 for step in counts for layer in step):
                raise RuntimeError("Dropped assignments")
            row["routing"] = [
                {
                    "empty": sum(layer.count(0) for layer in step),
                    "max_counts": [max(layer) for layer in step],
                    "total": sum(map(sum, step)),
                }
                for step in counts
            ]
        rows.append(row)
        print(variant, balance, row["after"], flush=True)
        args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
