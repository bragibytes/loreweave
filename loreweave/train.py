"""Training script for Loreweave.

This is mostly used internally when you run `loreweave new` with a new style.
You usually don't need to call this directly.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from .data import build_dataset, describe, get_vocab
from .model import CharMLP, CharMLPConfig, Adam, create_model
from .generate import generate_many, save_model


@dataclass
class TrainConfig:
    context_size: int = 4
    epochs: int = 380
    batch_size: int = 32
    lr: float = 0.03
    seed: int = 1337
    print_every: int = 80
    sample_every: int = 999999   # disabled by default for clean writer UX
    sample_count: int = 5
    save_path: str = "loreweave_fantasy.npz"


def train(cfg: TrainConfig, style: str | None = None, quiet: bool = False) -> CharMLP:
    if not quiet:
        print("=" * 58)
        print("Loreweave — training a fantasy name generator")
        print(describe(style))
        print("=" * 58)
    
    # Data
    X, Y = build_dataset(context_size=cfg.context_size, style=style)
    n = len(X)
    if not quiet:
        print(f"Training on {n} examples | batch_size={cfg.batch_size}")
    
    # Model
    np.random.seed(cfg.seed)
    model = create_model(context_size=cfg.context_size, seed=cfg.seed)
    if not quiet:
        print(f"Model has {model.num_params():,} parameters")
    
    # Optimizer (Adam is forgiving for tiny models)
    opt = Adam(model.parameters(), lr=cfg.lr)
    
    # Training loop
    losses = []
    t0 = time.time()
    
    for epoch in range(1, cfg.epochs + 1):
        # Sample a random mini-batch
        ix = np.random.randint(0, n, size=cfg.batch_size)
        Xb, Yb = X[ix], Y[ix]
        
        # Forward + loss + gradient of loss w.r.t. logits
        loss, dlogits = model.loss_and_grad(Xb, Yb)
        
        # Backward through the network
        model.backward(dlogits)
        
        # Collect grads in the same order as parameters()
        grads = [model.d_embed, model.d_W1, model.d_b1, model.d_W2, model.d_b2]
        opt.step(grads)
        
        losses.append(loss)
        
        # Logging
        if not quiet and (epoch % cfg.print_every == 0 or epoch == 1):
            avg_loss = np.mean(losses[-cfg.print_every:])
            dt = time.time() - t0
            print(f"epoch {epoch:5d} | loss {avg_loss:.4f} | elapsed {dt:.1f}s")
        
        # Live generation samples (disabled in quiet mode)
        if not quiet and epoch % cfg.sample_every == 0:
            samples = generate_many(
                model,
                n=cfg.sample_count,
                prompt="",
                temperature=0.8,
                seed=epoch,
            )
            print("  samples →", "  |  ".join(s.strip() for s in samples))
            print()
    
    total_time = time.time() - t0
    final_loss = np.mean(losses[-50:]) if losses else 0.0

    if not quiet:
        print(f"\nTraining complete in {total_time:.1f}s")
        print(f"Final loss: {final_loss:.4f}")
        print(f"Saved → {cfg.save_path}")
    
    save_model(model, cfg.save_path)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train groknet from scratch")
    parser.add_argument("--epochs", type=int, default=2500, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=0.03, help="Adam learning rate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context", type=int, default=4, help="Context window size")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--save", type=str, default="groknet_checkpoint.npz")
    parser.add_argument("--no-samples", action="store_true", help="Disable live samples during training")
    args = parser.parse_args()
    
    cfg = TrainConfig(
        context_size=args.context,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        save_path=args.save,
        sample_every=999999 if args.no_samples else 300,
    )
    train(cfg)


if __name__ == "__main__":
    main()
