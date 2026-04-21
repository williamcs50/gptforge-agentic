"""Pytest suite for the NumPy self-attention head implementation."""

from pathlib import Path
import sys

import numpy as np
import pytest

# Ensure the project root (containing attention.py) is importable under pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import SelfAttentionHead, softmax


def test_initialization_shapes_and_dimensions() -> None:
    """It stores dimensions and initializes projection matrices with correct shapes."""
    d_model, d_head = 64, 16
    head = SelfAttentionHead(d_model=d_model, d_head=d_head)

    assert head.d_model == d_model
    assert head.d_head == d_head
    assert head.W_q.shape == (d_model, d_head)
    assert head.W_k.shape == (d_model, d_head)
    assert head.W_v.shape == (d_model, d_head)


def test_initialization_is_seed_reproducible() -> None:
    """Two instances produce identical weights because the seed is fixed."""
    head_a = SelfAttentionHead(d_model=64, d_head=16)
    head_b = SelfAttentionHead(d_model=64, d_head=16)

    assert np.array_equal(head_a.W_q, head_b.W_q)
    assert np.array_equal(head_a.W_k, head_b.W_k)
    assert np.array_equal(head_a.W_v, head_b.W_v)


def test_forward_output_shape_for_expected_dimensions() -> None:
    """Forward pass returns (batch_size, seq_len, d_head) for standard inputs."""
    d_model, d_head = 64, 16
    batch_size, seq_len = 1, 5
    head = SelfAttentionHead(d_model=d_model, d_head=d_head)

    rng = np.random.default_rng(7)
    x = rng.standard_normal((batch_size, seq_len, d_model), dtype=np.float64)

    out = head.forward(x)
    assert out.shape == (batch_size, seq_len, d_head)


def test_causal_mask_keeps_first_token_output_identical_when_later_token_changes() -> (
    None
):
    """
    Causal masking prevents future-token changes from affecting earlier outputs.

    This test reuses the same masking logic from the existing masking script.
    """
    d_model = 64
    d_head = 16
    batch_size = 1
    seq_len = 5

    head = SelfAttentionHead(d_model, d_head)

    np.random.seed(42)
    x = np.random.randn(batch_size, seq_len, d_model).astype(np.float64)

    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    mask = mask[None, :, :]

    out1 = head.forward(x, mask)

    x_modified = x.copy()
    x_modified[0, -1, :] = np.random.randn(d_model) * 10.0

    out2 = head.forward(x_modified, mask)

    first_token_diff = np.max(np.abs(out1[0, 0, :] - out2[0, 0, :]))
    assert first_token_diff < 1e-8


def test_attention_weights_sum_to_one_per_position() -> None:
    """Softmax-normalized attention weights sum to 1 within tolerance."""
    d_model, d_head = 64, 16
    batch_size, seq_len = 2, 5
    head = SelfAttentionHead(d_model=d_model, d_head=d_head)

    rng = np.random.default_rng(123)
    x = rng.standard_normal((batch_size, seq_len, d_model), dtype=np.float64)

    q = x @ head.W_q
    k = x @ head.W_k
    scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_head)
    attn_weights = softmax(scores, axis=-1)

    sums = np.sum(attn_weights, axis=-1)
    assert np.allclose(sums, 1.0, atol=1e-6)


def test_forward_raises_for_wrong_input_ndim() -> None:
    """Forward rejects input that is not rank-3."""
    head = SelfAttentionHead(d_model=64, d_head=16)
    x_bad = np.random.randn(5, 64).astype(np.float64)

    with pytest.raises(ValueError, match="x must have shape"):
        head.forward(x_bad)


def test_forward_raises_for_wrong_last_dimension() -> None:
    """Forward rejects inputs whose last dimension does not match d_model."""
    head = SelfAttentionHead(d_model=64, d_head=16)
    x_bad = np.random.randn(1, 5, 32).astype(np.float64)

    with pytest.raises(ValueError, match="Expected x.shape\\[-1\\]"):
        head.forward(x_bad)


def test_forward_without_mask_matches_manual_unmasked_computation() -> None:
    """mask=None path matches explicit unmasked scaled dot-product attention."""
    d_model, d_head = 64, 16
    batch_size, seq_len = 2, 5
    head = SelfAttentionHead(d_model=d_model, d_head=d_head)

    rng = np.random.default_rng(2024)
    x = rng.standard_normal((batch_size, seq_len, d_model), dtype=np.float64)

    out = head.forward(x, mask=None)

    q = x @ head.W_q
    k = x @ head.W_k
    v = x @ head.W_v
    scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_head)
    expected = softmax(scores, axis=-1) @ v

    assert out.shape == (batch_size, seq_len, d_head)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, expected, atol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-q", "-s"])
