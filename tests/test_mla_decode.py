"""Compare the shared latent-cache path with explicit K/V recovery on CUDA."""

import pytest
import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import require_gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rank", [128, 192, 256])
@torch.no_grad()
def test_shared_decode(rank):
    device = require_gpu()
    torch.manual_seed(43)
    with torch.device(device):
        model = SparkModel(
            SparkConfig(
                vocab_size=128,
                max_seq_len=32,
                n_layers=2,
                d_model=256,
                n_heads=4,
                n_kv_heads=2,
                d_ff=512,
                mixer_type="mla",
                mla_kv_lora_rank=rank,
            )
        ).eval()
        tokens = torch.randint(128, (2, 16))
    reference = model(tokens)[0]
    for layer in model.backbone.layers:
        layer.mixer.shared_decode = True
    cache = model(tokens[:, :7], use_cache=True)[2]
    for start, stop in [(7, 8), (8, 14), (14, 15), (15, 16)]:
        actual, _, cache = model(tokens[:, start:stop], kv_caches=cache, use_cache=True)
        torch.testing.assert_close(actual, reference[:, start:stop], atol=1e-5, rtol=1e-4)
        assert all(z.shape == (2, 1, stop, rank) and k.shape == (2, 1, stop, 32) for z, k in cache)
