"""Pytest suite for the nanoGPT-style language model."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Type

import pytest
import torch


SEED = 1234
VOCAB_SIZE = 32
N_EMBD = 16
N_HEAD = 4
N_LAYER = 2
BLOCK_SIZE = 8


def _load_gpt_classes() -> tuple[Type[torch.nn.Module], Type[torch.nn.Module]]:
    """Load GPT classes from project root in a path-safe way."""
    gpt_path = Path(__file__).resolve().parents[1] / "gpt.py"
    spec = importlib.util.spec_from_file_location("gpt", gpt_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {gpt_path}")

    gpt_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpt_module)
    return gpt_module.GPTLanguageModel, gpt_module.Head


GPTLanguageModel, Head = _load_gpt_classes()


def _build_model() -> torch.nn.Module:
    """Create a deterministic test model with small dimensions."""
    torch.manual_seed(SEED)
    return GPTLanguageModel(
        vocab_size=VOCAB_SIZE,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
        dropout=0.0,
    )


def expected_param_count(
    *, vocab_size: int, n_embd: int, n_head: int, n_layer: int, block_size: int
) -> int:
    """Compute expected trainable parameter count from architecture definition."""
    del n_head  # n_head partitions attention projections but does not change total params.

    total = 0
    # Embeddings
    total += vocab_size * n_embd  # token embedding table
    total += block_size * n_embd  # positional embedding table

    # Per-transformer block
    # LayerNorms (ln1 and ln2): weight + bias each.
    per_block_ln = 4 * n_embd
    # Multi-head attention:
    # Q, K, V linear projections (bias=False): 3 * (n_embd * n_embd)
    # Output projection with bias: (n_embd * n_embd) + n_embd
    per_block_attn = (4 * n_embd * n_embd) + n_embd
    # FeedForward:
    # Linear(n_embd, 4n_embd) + bias(4n_embd)
    # Linear(4n_embd, n_embd) + bias(n_embd)
    per_block_ffn = (8 * n_embd * n_embd) + (5 * n_embd)
    total += n_layer * (per_block_ln + per_block_attn + per_block_ffn)

    # Final LayerNorm
    total += 2 * n_embd
    # LM head
    total += (n_embd * vocab_size) + vocab_size
    return total


def test_forward_returns_expected_logits_shape_and_scalar_loss() -> None:
    model = _build_model()
    batch_size, seq_len = 4, 6
    idx = torch.randint(VOCAB_SIZE, (batch_size, seq_len))
    targets = torch.randint(VOCAB_SIZE, (batch_size, seq_len))

    logits, loss = model(idx, targets)

    assert logits.shape == (batch_size, seq_len, VOCAB_SIZE)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    print("✓ Forward pass shape/loss check passed")


def test_forward_inference_mode_targets_none_returns_no_loss() -> None:
    model = _build_model()
    idx = torch.randint(VOCAB_SIZE, (2, 5))
    logits, loss = model(idx, targets=None)

    assert logits.shape == (2, 5, VOCAB_SIZE)
    assert loss is None
    print("✓ Inference mode (targets=None) check passed")


def test_generate_appends_tokens_and_preserves_prefix() -> None:
    model = _build_model()
    model.eval()
    idx = torch.randint(VOCAB_SIZE, (2, 3))
    original = idx.clone()

    torch.manual_seed(999)
    out = model.generate(idx, max_new_tokens=5)

    assert out.shape == (2, 8)
    assert torch.equal(out[:, :3], original)
    assert torch.all((out >= 0) & (out < VOCAB_SIZE)).item()
    print("✓ Generation shape/prefix check passed")


def test_parameter_count_matches_expected_architecture_formula() -> None:
    model = _build_model()
    actual = sum(p.numel() for p in model.parameters())
    expected = expected_param_count(
        vocab_size=VOCAB_SIZE,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
    )
    assert actual == expected
    print(f"✓ Parameter count check passed ({actual} params)")


def test_edge_case_batch_size_one_and_block_size_one() -> None:
    tiny_model = GPTLanguageModel(
        vocab_size=11,
        n_embd=8,
        n_head=2,
        n_layer=1,
        block_size=1,
        dropout=0.0,
    )
    idx = torch.randint(11, (1, 1))
    targets = torch.randint(11, (1, 1))

    logits, loss = tiny_model(idx, targets)
    assert logits.shape == (1, 1, 11)
    assert loss is not None
    assert torch.isfinite(loss).item()

    generated = tiny_model.generate(idx.clone(), max_new_tokens=3)
    assert generated.shape == (1, 4)
    print("✓ Edge case (batch_size=1, block_size=1) check passed")


def test_simulated_causal_masking_prevents_future_information_leak() -> None:
    # Build an isolated attention head where Q/K/V are identity maps.
    head = Head(n_embd=4, head_size=4, block_size=2, dropout=0.0)
    with torch.no_grad():
        identity = torch.eye(4)
        head.key.weight.copy_(identity)
        head.query.weight.copy_(identity)
        head.value.weight.copy_(identity)
    head.eval()

    x = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]]])
    x_modified = x.clone()
    x_modified[0, 1] = torch.tensor([0.0, -10.0, 3.0, 2.0])

    out_a = head(x)
    out_b = head(x_modified)

    assert torch.allclose(out_a[:, 0, :], out_b[:, 0, :], atol=1e-7)
    assert not torch.allclose(out_a[:, 1, :], out_b[:, 1, :], atol=1e-7)
    print("✓ Simulated causal masking check passed")


def test_robustness_raises_for_sequence_length_exceeding_block_size() -> None:
    model = _build_model()
    idx = torch.randint(VOCAB_SIZE, (2, BLOCK_SIZE + 1))
    with pytest.raises(ValueError, match="block size is"):
        model(idx)
    print("✓ Robustness check for overlong sequence passed")


def test_robustness_raises_for_invalid_embedding_head_divisibility() -> None:
    with pytest.raises(ValueError, match="must be divisible by n_head"):
        GPTLanguageModel(
            vocab_size=20,
            n_embd=10,  # Not divisible by n_head=3
            n_head=3,
            n_layer=1,
            block_size=4,
            dropout=0.0,
        )
    print("✓ Robustness check for n_embd divisibility passed")


def test_generate_handles_context_longer_than_block_size() -> None:
    model = _build_model()
    model.eval()
    long_context = torch.randint(VOCAB_SIZE, (1, BLOCK_SIZE + 3))
    out = model.generate(long_context, max_new_tokens=2)
    assert out.shape == (1, BLOCK_SIZE + 5)
    print("✓ Long-context generation cropping check passed")


if __name__ == "__main__":
    pytest.main([__file__, "-q", "-s"])
