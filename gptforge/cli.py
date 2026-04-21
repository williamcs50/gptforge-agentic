"""Command-line interface for GPTForge."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .training import generate_text, train


def _add_shared_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--block-size", type=int, default=32, help="Context window length."
    )
    parser.add_argument("--n-embd", type=int, default=64, help="Embedding dimension.")
    parser.add_argument("--n-head", type=int, default=4, help="Attention head count.")
    parser.add_argument(
        "--n-layer", type=int, default=3, help="Transformer block count."
    )
    parser.add_argument(
        "--dropout", type=float, default=0.2, help="Dropout probability."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=3e-3, help="Peak learning rate."
    )
    parser.add_argument(
        "--min-learning-rate", type=float, default=3e-4, help="Minimum learning rate."
    )
    parser.add_argument(
        "--max-iter", type=int, default=1000, help="Training step count."
    )
    parser.add_argument(
        "--eval-interval", type=int, default=100, help="Evaluation frequency."
    )
    parser.add_argument(
        "--eval-iters", type=int, default=25, help="Batches per evaluation."
    )
    parser.add_argument(
        "--warmup-iters", type=int, default=100, help="Warmup steps for LR schedule."
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.01, help="AdamW weight decay."
    )
    parser.add_argument(
        "--grad-clip-norm", type=float, default=1.0, help="Gradient clipping max norm."
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Torch device, e.g. cpu or cuda."
    )
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory used for checkpoint writes and reads.",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="gptforge.pt",
        help="Checkpoint filename stored in checkpoint-dir.",
    )
    parser.add_argument(
        "--sample-tokens", type=int, default=200, help="Post-train sample token count."
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run lightweight forward/step/tokens-per-second benchmarks after training.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="gptforge",
        description="GPTForge 2.0: train and sample from a nanoGPT-style language model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Train a model and save checkpoint."
    )
    _add_shared_train_args(train_parser)

    generate_parser = subparsers.add_parser(
        "generate", help="Generate text from a saved checkpoint."
    )
    generate_parser.add_argument(
        "--prompt", type=str, required=True, help="Prompt text to continue from."
    )
    generate_parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Number of tokens to sample after prompt.",
    )
    generate_parser.add_argument(
        "--device", type=str, default="cpu", help="Torch device for generation."
    )
    generate_parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory containing checkpoint.",
    )
    generate_parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="gptforge.pt",
        help="Checkpoint filename to load.",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        batch_size=args.batch_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        max_iter=args.max_iter,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        warmup_iters=args.warmup_iters,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        device=args.device,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=args.checkpoint_name,
        sample_tokens=args.sample_tokens,
        benchmark=args.benchmark,
    )


def main() -> None:
    """Entrypoint for module execution."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        train(_config_from_args(args))
        return

    if args.command == "generate":
        checkpoint_path = args.checkpoint_dir / args.checkpoint_name
        text = generate_text(
            checkpoint_path=checkpoint_path,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )
        print(text)
        return

    parser.error(f"Unsupported command: {args.command}")
