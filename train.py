"""
Train the tiny local lyric GPT.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig


PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DEFAULT_OUT_DIR = PROJECT_DIR / "checkpoints" / "latest"


def load_meta() -> dict:
    path = PROCESSED_DIR / "meta.json"
    if not path.exists():
        raise SystemExit("Run prepare.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def get_data(split: str) -> np.memmap:
    path = PROCESSED_DIR / f"{split}.bin"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run prepare.py first.")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data: np.memmap, batch_size: int, block_size: int, device: torch.device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i : i + block_size].astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i + 1 : i + block_size + 1].astype(np.int64))
        for i in ix
    ])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: GPT, train_data, val_data, args, device: torch.device) -> dict:
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tiny lyric GPT")
    parser.add_argument("--max-iters", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    meta = load_meta()
    train_data = get_data("train")
    val_data = get_data("val")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )

    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    start = time.time()

    print(f"Device: {device}")
    print(f"Vocab size: {meta['vocab_size']}")
    print(f"Model config: {config}")
    print(f"Training for {args.max_iters} iterations")

    for iteration in range(args.max_iters + 1):
        if iteration % args.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, args, device)
            elapsed = time.time() - start
            print(
                f"iter {iteration:05d} | "
                f"train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | "
                f"{elapsed:.1f}s"
            )

            if losses["val"] < best_val:
                best_val = losses["val"]
                ckpt = {
                    "model": model.state_dict(),
                    "model_config": config.to_dict(),
                    "meta": meta,
                    "iter": iteration,
                    "best_val_loss": best_val,
                }
                torch.save(ckpt, args.out_dir / "ckpt.pt")
                print(f"saved checkpoint: {args.out_dir / 'ckpt.pt'}")

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print("Done.")


if __name__ == "__main__":
    main()

