"""Training and inference helpers for GPTForge."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch

from .config import Config
from .model import GPTLanguageModel


def _sync_device_for_timing(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _run_benchmark(config: Config, vocab_size: int) -> None:
    """Run lightweight benchmark timings without affecting training behavior."""
    benchmark_batch = 64
    benchmark_block = 256
    benchmark_model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_layer=config.n_layer,
        block_size=benchmark_block,
        dropout=config.dropout,
    ).to(config.device)
    benchmark_optimizer = torch.optim.AdamW(
        benchmark_model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    xb = torch.randint(
        0,
        vocab_size,
        (benchmark_batch, benchmark_block),
        dtype=torch.long,
        device=config.device,
    )
    yb = torch.randint(
        0,
        vocab_size,
        (benchmark_batch, benchmark_block),
        dtype=torch.long,
        device=config.device,
    )

    benchmark_model.eval()
    with torch.no_grad():
        _sync_device_for_timing(config.device)
        forward_start = time.perf_counter()
        benchmark_model(xb, yb)
        _sync_device_for_timing(config.device)
        forward_time = time.perf_counter() - forward_start

    benchmark_model.train()
    _sync_device_for_timing(config.device)
    step_start = time.perf_counter()
    _, loss = benchmark_model(xb, yb)
    if loss is None:
        raise RuntimeError("Loss should not be None during benchmark training step.")
    benchmark_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    benchmark_optimizer.step()
    _sync_device_for_timing(config.device)
    step_time = time.perf_counter() - step_start
    tokens_per_second = (benchmark_batch * benchmark_block) / max(step_time, 1e-12)

    print("\n=== Benchmark Summary ===")
    print(f"device: {config.device}")
    print(f"forward pass time (batch=64, block=256): {forward_time * 1000:.2f} ms")
    print(f"training step time (forward+backward+optimizer): {step_time * 1000:.2f} ms")
    print(f"training throughput: {tokens_per_second:.2f} tokens/s")


def _build_default_text() -> str:
    return (
        "To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n"
        "The slings and arrows of outrageous fortune,\n"
        "Or to take arms against a sea of troubles,\n"
    ) * 20


def _build_token_maps(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: idx for idx, ch in enumerate(chars)}
    itos = {idx: ch for idx, ch in enumerate(chars)}
    return stoi, itos


def _encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text]


def _decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[idx] for idx in tokens)


def _save_checkpoint(
    checkpoint_path: Path,
    model: GPTLanguageModel,
    config: Config,
    stoi: dict[str, int],
    itos: dict[int, str],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": {
            "batch_size": config.batch_size,
            "block_size": config.block_size,
            "n_embd": config.n_embd,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "dropout": config.dropout,
        },
        "stoi": stoi,
        "itos": itos,
    }
    torch.save(payload, checkpoint_path)


def _load_checkpoint(
    checkpoint_path: Path, device: str
) -> tuple[GPTLanguageModel, dict[str, int], dict[int, str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_cfg = checkpoint["config"]
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]

    model = GPTLanguageModel(
        vocab_size=len(stoi),
        n_embd=int(model_cfg["n_embd"]),
        n_head=int(model_cfg["n_head"]),
        n_layer=int(model_cfg["n_layer"]),
        block_size=int(model_cfg["block_size"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, stoi, itos


def train(config: Config) -> None:
    """Train GPT model using the original exercise loop and defaults."""
    device = config.device
    torch.manual_seed(config.seed)

    text = _build_default_text()
    stoi, itos = _build_token_maps(text)
    data = torch.tensor(_encode(text, stoi), dtype=torch.long, device=device)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    def get_batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(source) - config.block_size - 1
        ix = torch.randint(0, max_start + 1, (config.batch_size,), device=device)
        x = torch.stack([source[i : i + config.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + config.block_size + 1] for i in ix])
        return x, y

    model = GPTLanguageModel(
        vocab_size=len(stoi),
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_layer=config.n_layer,
        block_size=config.block_size,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    @torch.no_grad()
    def estimate_loss() -> tuple[float, float]:
        model.eval()
        train_losses: list[float] = []
        val_losses: list[float] = []
        for _ in range(config.eval_iters):
            xb, yb = get_batch(train_data)
            _, loss = model(xb, yb)
            if loss is None:
                raise RuntimeError(
                    "Loss should not be None during training loss estimation."
                )
            train_losses.append(loss.item())

            xb, yb = get_batch(val_data)
            _, loss = model(xb, yb)
            if loss is None:
                raise RuntimeError(
                    "Loss should not be None during validation loss estimation."
                )
            val_losses.append(loss.item())

        model.train()
        return sum(train_losses) / len(train_losses), sum(val_losses) / len(val_losses)

    def get_lr(step: int) -> float:
        if step < config.warmup_iters:
            return config.learning_rate * (step + 1) / config.warmup_iters
        if step >= config.max_iter:
            return config.min_learning_rate
        progress = (step - config.warmup_iters) / (
            config.max_iter - config.warmup_iters
        )
        cosine_coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.min_learning_rate + cosine_coeff * (
            config.learning_rate - config.min_learning_rate
        )

    final_loss: torch.Tensor | None = None
    model.train()
    for step in range(config.max_iter + 1):
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        if loss is None:
            raise RuntimeError("Loss should not be None when targets are provided.")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.grad_clip_norm
        )
        optimizer.step()
        final_loss = loss.detach()

        if step % config.eval_interval == 0 or step == config.max_iter:
            train_loss, val_loss = estimate_loss()
            print(
                f"step {step:04d} | lr {lr:.6f} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | grad_norm {float(grad_norm):.3f}"
            )

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=config.sample_tokens)[0].tolist()
    sample_text = _decode(generated[1:], itos)

    if final_loss is None:
        raise RuntimeError("Training did not produce a final loss value.")

    _save_checkpoint(config.checkpoint_path, model, config, stoi, itos)
    print(f"final loss: {final_loss.item():.4f}")
    print("generated sample:")
    print(sample_text)
    print(f"checkpoint saved to: {config.checkpoint_path}")
    if config.benchmark:
        _run_benchmark(config=config, vocab_size=len(stoi))


def generate_text(
    checkpoint_path: Path,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> str:
    """Load a checkpoint and generate continuation text from a prompt."""
    model, stoi, itos = _load_checkpoint(checkpoint_path=checkpoint_path, device=device)
    prompt_ids = [_token for _token in _encode(prompt, stoi)]
    if not prompt_ids:
        prompt_ids = [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens)[0].tolist()
    return _decode(out, itos)
