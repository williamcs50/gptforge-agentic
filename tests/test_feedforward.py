"""Tests for FeedForward and SimpleBlock modules."""

import importlib
import sys
from pathlib import Path
from typing import Type

import pytest
import torch

BATCH_SIZE = 4
SEQ_LEN = 16
D_MODEL = 128
SEED = 42


def _load_model_classes() -> tuple[Type[torch.nn.Module], Type[torch.nn.Module]]:
    """Load model classes from the project root in a path-safe way."""
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    feedforward_module = importlib.import_module("feedforward")
    return feedforward_module.FeedForward, feedforward_module.SimpleBlock


FeedForward, SimpleBlock = _load_model_classes()


def test_feedforward_output_shape() -> None:
    """Test that FeedForward preserves the input tensor shape."""
    torch.manual_seed(SEED)

    x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    ffn = FeedForward(d_model=D_MODEL)
    y = ffn(x)

    assert y.shape == x.shape, f"Expected output shape {x.shape}, got {y.shape}"
    print("✓ FeedForward output shape matches input shape")


def test_simple_block_shape_and_gradient_flow() -> None:
    """Test SimpleBlock shape preservation and gradient propagation."""
    torch.manual_seed(SEED)

    x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL, requires_grad=True)
    block = SimpleBlock(d_model=D_MODEL)
    y = block(x)

    assert y.shape == x.shape, f"Expected output shape {x.shape}, got {y.shape}"
    print("✓ SimpleBlock output shape matches input shape")

    loss = y.sum()
    loss.backward()

    assert x.grad is not None, "Expected gradients on input tensor, got None"
    grad_norm = x.grad.norm().item()
    assert grad_norm > 0.0, f"Expected gradient norm > 0.0, got {grad_norm}"
    print(f"✓ Gradient flow check passed (norm={grad_norm:.6f})")


if __name__ == "__main__":
    pytest.main([__file__, "-q", "-s"])
