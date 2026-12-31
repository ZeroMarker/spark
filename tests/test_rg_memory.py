import pytest
import torch

from scripts.toy_rg_memory import MIXERS, generate_batch
from spark.config import SparkConfig
from spark.core.transformer import SparkModel


def model_for(mixer, window=5, block=3):
    torch.manual_seed(123)
    return SparkModel(
        SparkConfig(
            vocab_size=32,
            max_seq_len=300,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            mixer_type=mixer,
            rg_window_size=window,
            rg_block_size=block,
        )
    )


@pytest.mark.parametrize("mixer", MIXERS[1:])
@torch.no_grad()
def test_chunked_and_token_cache(mixer):
    model = model_for(mixer).eval()
    x = torch.randint(0, 32, (2, 97))
    expected = model(x)[0]
    for chunks in (x.split(1, 1), x.split([19, 1, 15, 45, 17], 1)):
        cache = None
        outputs = []
        for chunk in chunks:
            logits, _, cache = model(chunk, kv_caches=cache, use_cache=True)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="unpacked"):
        model(x, doc_ids=torch.zeros_like(x))


@pytest.mark.parametrize(("mixer", "slots"), list(zip(MIXERS[1:], (32, 39, 59), strict=True)))
@torch.no_grad()
def test_cache_storage_and_causality(mixer, slots):
    model = model_for(mixer, 32, 4).eval()
    x, _ = generate_batch(2, "cpu")
    logits, _, cache = model(x, use_cache=True)
    layer = cache[0]
    assert layer.slots == slots and layer.length == 258
    for pair in layer.levels + layer.children:
        for t in pair:
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
    x[:, 135:] = 0
    torch.testing.assert_close(model(x)[0][:, :135], logits[:, :135])


@pytest.mark.parametrize("mixer", MIXERS[2:])
def test_compiled_pooling_gradients(mixer):
    model = model_for(mixer)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    x = torch.randint(0, 32, (2, 48))
    _, loss, _ = compiled(x, targets=x)
    loss.backward()
    grad = model.backbone.layers[0].mixer.router[1].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_recall_targets():
    x, y = generate_batch(32, "cpu")
    labels = x[:, :256:16]
    counts = torch.nn.functional.one_hot(labels, 4).sum(1)
    assert torch.equal(counts.max(1).values, counts.gather(1, y[:, -2:-1]).flatten())
    match = x[:, :48] == x[:, -1:]
    assert (match.sum(1) == 1).all()
    assert torch.equal(x.gather(1, match.long().argmax(1, keepdim=True) + 1), y[:, -1:])


@torch.no_grad()
def test_top_two_replace_parents_without_duplicate_values():
    mixer = model_for("rg_memory_unfold", 2, 4).backbone.layers[0].mixer
    mixer.router[1].weight.zero_()
    # At position 13 three complete blocks precede the two local tokens.
    # Increasing scores select the second and third blocks.
    values = torch.arange(14.0).view(1, 1, 14, 1).expand(1, 2, 14, 8)
    queries = torch.ones(1, 4, 14, 8)
    (_, v), mask = mixer._memory(queries, (values, values), torch.arange(14), 14, None, None)
    selected = v[0, 0, mask[0, 0, -1], 0].sort().values
    torch.testing.assert_close(selected, torch.tensor([1.5, *range(4, 14)]))


@pytest.mark.parametrize("mixer", MIXERS[1:])
@torch.no_grad()
def test_short_context_matches_gqa(mixer):
    baseline = model_for("gqa")
    model = model_for(mixer)
    model.load_state_dict(baseline.state_dict(), strict=False)
    x = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(x)[0], baseline(x)[0])
