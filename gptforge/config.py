"""Configuration objects for GPTForge training and generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Runtime configuration used by training and generation flows."""

    batch_size: int = 16
    block_size: int = 32
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 3
    dropout: float = 0.2
    learning_rate: float = 3e-3
    min_learning_rate: float = 3e-4
    max_iter: int = 1000
    eval_interval: int = 100
    eval_iters: int = 25
    warmup_iters: int = 100
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    device: str = "cpu"
    seed: int = 1337
    checkpoint_dir: Path = Path("checkpoints")
    checkpoint_name: str = "gptforge.pt"
    sample_tokens: int = 200
    benchmark: bool = False

    @property
    def checkpoint_path(self) -> Path:
        """Return full checkpoint path from directory and file name."""
        return self.checkpoint_dir / self.checkpoint_name
