"""NumPy implementation of a single self-attention head."""

from __future__ import annotations

from typing import Optional

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Compute a numerically stable softmax along a given axis.

    Parameters
    ----------
    x : np.ndarray
        Input array.
    axis : int, default=-1
        Axis over which softmax is computed.

    Returns
    -------
    np.ndarray
        Softmax-normalized array with the same shape as `x`.
    """
    # Subtracting the max avoids overflow in exp for large values.
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class SelfAttentionHead:
    """
    Single self-attention head implemented with pure NumPy.

    This class performs the standard scaled dot-product attention:
        Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_head) + mask) V

    Parameters
    ----------
    d_model : int
        Input embedding dimension.
    d_head : int
        Per-head projection/output dimension.
    """

    def __init__(self, d_model: int, d_head: int) -> None:
        """
        Initialize learnable projection matrices W_q, W_k, and W_v.

        Weight initialization uses a Kaiming-style normal distribution scaled by
        sqrt(1 / d_model), with a fixed random seed for reproducibility.

        Parameters
        ----------
        d_model : int
            Input embedding dimension.
        d_head : int
            Per-head projection/output dimension.
        """
        if d_model <= 0 or d_head <= 0:
            raise ValueError("d_model and d_head must be positive integers.")

        self.d_model = d_model
        self.d_head = d_head

        rng = np.random.default_rng(42)
        scale = np.sqrt(1.0 / d_model)

        self.W_q = rng.standard_normal((d_model, d_head), dtype=np.float64) * scale
        self.W_k = rng.standard_normal((d_model, d_head), dtype=np.float64) * scale
        self.W_v = rng.standard_normal((d_model, d_head), dtype=np.float64) * scale

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute forward pass for a single self-attention head.

        Parameters
        ----------
        x : np.ndarray
            Input tensor of shape (batch_size, seq_len, d_model).
        mask : Optional[np.ndarray], default=None
            Additive attention mask broadcastable to score shape
            (batch_size, seq_len, seq_len). Typically contains 0 for valid
            positions and a large negative value (e.g., -1e9 or -np.inf) for
            masked positions. Supports common 2D and 3D mask layouts.

        Returns
        -------
        np.ndarray
            Attended values of shape (batch_size, seq_len, d_head).
        """
        if x.ndim != 3:
            raise ValueError("x must have shape (batch_size, seq_len, d_model).")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x.shape[-1] == {self.d_model}, got {x.shape[-1]}."
            )

        # Linear projections for queries, keys, and values.
        # Shapes: (B, T, D_model) @ (D_model, D_head) -> (B, T, D_head)
        q = x @ self.W_q
        k = x @ self.W_k
        v = x @ self.W_v

        # Scaled dot-product attention scores:
        # (B, T, D_head) @ (B, D_head, T) -> (B, T, T)
        scale = np.sqrt(self.d_head)
        scores = (q @ np.swapaxes(k, -1, -2)) / scale

        # Additive mask (if provided), expected to be broadcastable to (B, T, T).
        if mask is not None:
            if mask.ndim not in (2, 3):
                raise ValueError("mask must be 2D or 3D and broadcastable to scores.")
            try:
                scores = scores + mask
            except ValueError as exc:
                raise ValueError(
                    "mask is not broadcastable to attention score shape "
                    f"{scores.shape}; got mask shape {mask.shape}."
                ) from exc

        # Attention probabilities over key positions.
        attn_weights = softmax(scores, axis=-1)

        # Weighted sum of values: (B, T, T) @ (B, T, D_head) -> (B, T, D_head)
        return attn_weights @ v
