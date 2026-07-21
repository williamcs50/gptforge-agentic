# GPTForge 2.0

Production-ready, nanoGPT-style language model training project with a clean Python package,
typed APIs, and an ergonomic command-line interface.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install pytest numpy
```

## Installation from GitHub

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install "git+https://github.com/williamcs50/gptforge.git"
```

## Quick Start

```bash
# Train with defaults and save checkpoint
python -m gptforge train

# Generate from a saved checkpoint
python -m gptforge generate --prompt "To be, or not to be"
```

## CLI Reference

### `python -m gptforge train`

Train a GPT model and save a checkpoint.

Common options:

- `--batch-size`
- `--block-size`
- `--n-embd`
- `--n-head`
- `--n-layer`
- `--dropout`
- `--learning-rate`
- `--min-learning-rate`
- `--max-iter`
- `--eval-interval`
- `--eval-iters`
- `--warmup-iters`
- `--weight-decay`
- `--grad-clip-norm`
- `--device`
- `--seed`
- `--checkpoint-dir`
- `--checkpoint-name`
- `--sample-tokens`

Example:

```bash
python -m gptforge train \
  --batch-size 32 \
  --block-size 64 \
  --n-embd 128 \
  --n-head 4 \
  --n-layer 4 \
  --learning-rate 0.003 \
  --max-iter 2000 \
  --device cpu
```

### `python -m gptforge generate`

Load a checkpoint and continue text from a prompt.

Options:

- `--prompt` (required)
- `--max-new-tokens`
- `--device`
- `--checkpoint-dir`
- `--checkpoint-name`

Example:

```bash
python -m gptforge generate \
  --prompt "Friends, Romans, countrymen" \
  --max-new-tokens 160 \
  --checkpoint-dir checkpoints \
  --checkpoint-name gptforge.pt
```

## Benchmarking

Run training with `--benchmark` to print lightweight runtime metrics after training:

```bash
python -m gptforge train --benchmark
```

The benchmark summary includes:

- Forward pass time for `batch=64`, `block=256`
- Full training step time (`forward + backward + optimizer`)
- Training throughput in tokens/second

## Package Layout

- `gptforge/` - package with CLI, config, model, and training runtime
- `attention.py` - NumPy self-attention exercise implementation
- `feedforward.py` - feedforward/block exercise implementation
- `data_pipeline.py` - tokenizer and dataloader utilities
- `tests/` - pytest suites for model, attention, and feedforward components

## Notes

This repository was polished using agentic workflows focused on packaging, CLI ergonomics,
typing, formatting, and maintainability while preserving the core model/training behavior.

