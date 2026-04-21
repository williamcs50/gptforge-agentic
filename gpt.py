"""Compatibility module re-exporting model symbols from `gptforge.model`."""

from gptforge.model import (
    Block,
    FeedForward,
    GPTLanguageModel,
    Head,
    MultiHeadAttention,
)

__all__ = ["Head", "MultiHeadAttention", "FeedForward", "Block", "GPTLanguageModel"]
