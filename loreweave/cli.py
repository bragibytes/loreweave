"""Loreweave command-line interface.

A friendly tool for fiction writers and dungeon masters to generate
fantasy names, places, spells, and more.

    loreweave new
    loreweave new --style elven
    loreweave styles
"""

from __future__ import annotations

import argparse

from .data import describe, get_styles, build_corpus
from .generate import generate_many, load_trained_model, sample
from .model import create_model
from .train import TrainConfig, train
from .traditional import generate_traditional, get_traditional_styles


def cmd_new(args):
    """The main command writers and DMs will use."""
    style = args.style

    # Use the reliable traditional generator by default (excellent results)
    # The neural version can be enabled with --ai if someone wants to experiment
    if not args.ai:
        names = generate_traditional(
            style=style,
            count=args.count,
            prompt=args.prompt or "",
            seed=args.seed,
        )

        print(f"\n✨ {len(names)} fantasy names")
        if style:
            print(f"   Style: {style}\n")
        else:
            print()

        for name in names:
            print(f"   {name}")
        return

    # --- Experimental neural path (kept for tinkerers) ---
    checkpoint = args.checkpoint or f"loreweave_{style or 'fantasy'}.npz"
    try:
        model = load_trained_model(checkpoint, context_size=args.context)
    except FileNotFoundError:
        print(f"No trained model found for style '{style or 'fantasy'}'.")
        print("Training a quick neural model (experimental)...\n")
        cfg = TrainConfig(epochs=380, save_path=checkpoint)
        model = train(cfg, style=style, quiet=True)
        print()

    samples = generate_many(
        model,
        n=args.count,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )

    print(f"\n✨ {len(samples)} fantasy names (neural/experimental)")
    if style:
        print(f"   Style: {style}\n")
    else:
        print()

    for s in samples:
        name = s.replace(".", "").strip()
        if name:
            print(f"   {name.capitalize()}")


def cmd_styles(_args):
    """List available fantasy styles."""
    styles = get_traditional_styles()
    print("Available styles:\n")
    for style in styles:
        print(f"   --style {style}")
    print("\nExample:")
    print("   loreweave new --style elven --count 12")
    print("\nAdd --ai to use the experimental neural generator instead.")


def cmd_train(args):
    """Advanced: retrain a model (mostly for tinkerers)."""
    cfg = TrainConfig(
        epochs=args.epochs,
        save_path=args.save,
    )
    train(cfg, style=args.style)


def main():
    parser = argparse.ArgumentParser(
        prog="loreweave",
        description="Loreweave — Generate authentic fantasy names for writers and dungeon masters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  loreweave new                      # Quick fantasy names
  loreweave new --style elven        # Elven-sounding names
  loreweave new --style dark --count 15
  loreweave styles                   # See all available flavors

Add --ai to try the experimental neural network generator.

Made for fiction authors, worldbuilders, and tabletop GMs.
        """
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Main command for writers & DMs
    p_new = sub.add_parser("new", help="Generate fantasy names (the command you'll use most)")
    p_new.add_argument("--style", "-s", type=str, default=None,
                       help="Fantasy flavor (elven, dwarven, dark, arcane, places, orcish)")
    p_new.add_argument("--count", "-n", type=int, default=10,
                       help="How many names to generate")
    p_new.add_argument("--prompt", "-p", type=str, default="",
                       help="Starting letters (e.g. 'ael', 'thor', 'z')")
    p_new.add_argument("--temperature", type=float, default=0.85,
                       help="Creativity level (0.6 = safe, 1.1 = wild)")
    p_new.add_argument("--max-tokens", type=int, default=22)
    p_new.add_argument("--context", type=int, default=4)
    p_new.add_argument("--checkpoint", "-c", type=str, default=None,
                       help="Use a specific trained model file")
    p_new.add_argument("--seed", type=int, default=None)
    p_new.add_argument("--ai", action="store_true",
                       help="Use the experimental neural network instead of the reliable generator")
    p_new.set_defaults(func=cmd_new)

    # List styles
    p_styles = sub.add_parser("styles", help="List available fantasy name styles")
    p_styles.set_defaults(func=cmd_styles)

    # Advanced training (hidden from most users)
    p_train = sub.add_parser("train", help="Retrain a model (advanced)")
    p_train.add_argument("--style", "-s", type=str, default=None)
    p_train.add_argument("--epochs", type=int, default=380)
    p_train.add_argument("--save", type=str, default="loreweave_fantasy.npz")
    p_train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
