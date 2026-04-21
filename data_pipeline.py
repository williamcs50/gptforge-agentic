"""Data pipeline utilities for GPTForge 2.0.

This module provides:
- A character-level tokenizer
- A next-token prediction dataset
- A helper to load Tiny Shakespeare and create train/val DataLoaders

The implementation is intentionally lightweight and production-ready:
- Type hints throughout
- Structured logging
- Clear, modular APIs for training scripts
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


LOGGER = logging.getLogger(__name__)

TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_DATA_PATH = DEFAULT_DATA_DIR / "tinyshakespeare.txt"


class CharTokenizer:
    """Character-level tokenizer for language modeling."""

    def __init__(self, text: str) -> None:
        if not text:
            raise ValueError("Tokenizer initialization text must be non-empty.")
        chars = sorted(set(text))
        self._stoi = {ch: idx for idx, ch in enumerate(chars)}
        self._itos = {idx: ch for idx, ch in enumerate(chars)}
        LOGGER.info("Tokenizer initialized with vocab size=%d", self.vocab_size)

    @property
    def vocab_size(self) -> int:
        """Return number of unique tokens."""
        return len(self._stoi)

    def encode(self, text: str) -> list[int]:
        """Encode string into token IDs."""
        try:
            return [self._stoi[ch] for ch in text]
        except KeyError as exc:
            unknown = exc.args[0]
            raise ValueError(f"Unknown character for tokenizer: {unknown!r}") from exc

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs back to text."""
        try:
            return "".join(self._itos[idx] for idx in token_ids)
        except KeyError as exc:
            bad_id = exc.args[0]
            raise ValueError(f"Unknown token id for tokenizer: {bad_id!r}") from exc


class TextDataset(Dataset[tuple[Tensor, Tensor]]):
    """Dataset for next-token prediction with fixed context length.

    Each item returns:
    - x: tokens[i : i + block_size]
    - y: tokens[i + 1 : i + block_size + 1]
    """

    def __init__(self, token_ids: list[int], block_size: int) -> None:
        if block_size < 1:
            raise ValueError("block_size must be >= 1.")
        if len(token_ids) <= block_size:
            raise ValueError(
                "token_ids length must be greater than block_size "
                f"(got len={len(token_ids)}, block_size={block_size})."
            )
        self.block_size = block_size
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self) -> int:
        return self.data.size(0) - self.block_size

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


@dataclass(frozen=True)
class DataPipelineArtifacts:
    """Container for data objects needed during training."""

    train_loader: DataLoader[tuple[Tensor, Tensor]]
    val_loader: DataLoader[tuple[Tensor, Tensor]]
    tokenizer: CharTokenizer
    train_dataset: TextDataset
    val_dataset: TextDataset
    raw_text: str


def _ensure_tiny_shakespeare(path: Path) -> None:
    """Download Tiny Shakespeare if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        LOGGER.info("Using existing dataset at %s", path)
        return
    LOGGER.info("Downloading Tiny Shakespeare to %s", path)
    urlretrieve(TINY_SHAKESPEARE_URL, path)
    LOGGER.info("Download complete.")


# Manual tweak by William Opyrchal
def load_and_prepare_data(
    *,
    block_size: int = 256,
    batch_size: int = 64,
    data_path: Path = DEFAULT_DATA_PATH,
    train_ratio: float = 0.9,
    num_workers: int = 0,
    pin_memory: bool = torch.cuda.is_available(),
) -> DataPipelineArtifacts:
    """Load Tiny Shakespeare, tokenize, split, and create DataLoaders.

    Args:
        block_size: Context window size for autoregressive prediction.
        batch_size: Batch size for train and validation loaders.
        data_path: Local path to Tiny Shakespeare text file.
        train_ratio: Fraction used for training split.
        num_workers: Number of subprocesses for DataLoader.
        pin_memory: Whether to pin memory in DataLoaders.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be between 0 and 1 (exclusive).")

    _ensure_tiny_shakespeare(data_path)
    raw_text = data_path.read_text(encoding="utf-8")
    LOGGER.info("Loaded dataset with %d characters", len(raw_text))

    tokenizer = CharTokenizer(raw_text)
    all_tokens = tokenizer.encode(raw_text)

    split_idx = int(len(all_tokens) * train_ratio)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    train_dataset = TextDataset(train_tokens, block_size=block_size)
    val_dataset = TextDataset(val_tokens, block_size=block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    LOGGER.info(
        "Prepared data | vocab=%d | train_tokens=%d | val_tokens=%d | block_size=%d | batch_size=%d",
        tokenizer.vocab_size,
        len(train_tokens),
        len(val_tokens),
        block_size,
        batch_size,
    )

    return DataPipelineArtifacts(
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        raw_text=raw_text,
    )


def _run_smoke_test() -> None:
    """Simple sanity check for data pipeline behavior."""
    artifacts = load_and_prepare_data(block_size=64, batch_size=8)
    x_batch, y_batch = next(iter(artifacts.train_loader))

    LOGGER.info(
        "Smoke test batch shapes | x=%s y=%s",
        tuple(x_batch.shape),
        tuple(y_batch.shape),
    )
    print(f"x_batch shape: {tuple(x_batch.shape)}")
    print(f"y_batch shape: {tuple(y_batch.shape)}")
    print(f"vocab_size: {artifacts.tokenizer.vocab_size}")

    sample_x = x_batch[0].tolist()
    sample_y = y_batch[0].tolist()
    print("sample x decoded:")
    print(artifacts.tokenizer.decode(sample_x))
    print("sample y decoded:")
    print(artifacts.tokenizer.decode(sample_y))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    _run_smoke_test()
