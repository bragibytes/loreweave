"""Name generation for Loreweave (fantasy writers & dungeon masters)."""

from __future__ import annotations

import numpy as np

from .data import get_vocab, build_corpus
from .model import CharMLP, CharMLPConfig


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi.get(ch, 0) for ch in text]


def decode(indices: list[int] | np.ndarray, itos: dict[int, str]) -> str:
    return "".join(itos[int(i)] for i in indices)


def sample(
    model: CharMLP,
    prompt: str = "",
    max_new_tokens: int = 18,
    temperature: float = 0.85,
    seed: int | None = None,
) -> str:
    """Generate one fantasy name.
    
    For name generation we do *not* stop early on "." — we generate a chunk
    then clean it up. This works much better for longer fantasy names.
    """
    if seed is not None:
        np.random.seed(seed)
    
    _, stoi, itos = get_vocab()
    C = model.config
    context_size = C.context_size
    
    # Start with the prompt + left-padding
    context = [0] * context_size
    for ch in prompt.lower():
        if ch in stoi:
            context = context[1:] + [stoi[ch]]
    
    generated = list(context)
    
    for _ in range(max_new_tokens):
        ctx = np.array([generated[-context_size:]], dtype=np.int32)
        logits = model.forward(ctx)
        
        logits = logits[0] / max(temperature, 1e-6)
        logits_max = np.max(logits)
        exp = np.exp(logits - logits_max)
        probs = exp / np.sum(exp)
        
        next_ix = np.random.choice(len(probs), p=probs)
        generated.append(int(next_ix))
    
    # Decode and clean for human use
    raw = decode(generated[context_size:], itos)
    # Remove the training separator and weird characters
    clean = raw.replace(".", " ").strip()
    # Take the first "word-like" chunk
    for token in clean.split():
        token = token.strip()
        if len(token) >= 3:
            return token
    return clean[:18] if clean else "aelor"


def generate_many(
    model: CharMLP,
    n: int = 10,
    prompt: str = "",
    max_new_tokens: int = 18,
    temperature: float = 0.75,
    seed: int | None = None,
) -> list[str]:
    """Generate n independent samples."""
    if seed is not None:
        np.random.seed(seed)
    return [
        sample(model, prompt=prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        for _ in range(n)
    ]


def load_trained_model(path: str = "loreweave_fantasy.npz", context_size: int = 4) -> CharMLP:
    """Load a model saved by train.py (simple .npz format)."""
    data = np.load(path)
    
    cfg = CharMLPConfig(
        vocab_size=int(data["vocab_size"]),
        context_size=int(data["context_size"]),
        embed_dim=int(data["embed_dim"]),
        hidden_dim=int(data["hidden_dim"]),
    )
    model = CharMLP(cfg)
    
    # Restore weights
    model.embed = data["embed"]
    model.W1 = data["W1"]
    model.b1 = data["b1"]
    model.W2 = data["W2"]
    model.b2 = data["b2"]
    
    return model


def save_model(model: CharMLP, path: str = "loreweave_fantasy.npz"):
    """Save model weights in a tiny, portable .npz file."""
    C = model.config
    np.savez(
        path,
        embed=model.embed,
        W1=model.W1, b1=model.b1,
        W2=model.W2, b2=model.b2,
        vocab_size=C.vocab_size,
        context_size=C.context_size,
        embed_dim=C.embed_dim,
        hidden_dim=C.hidden_dim,
    )


if __name__ == "__main__":
    from .model import create_model
    from .data import get_styles
    
    print("Loreweave — fantasy name generator")
    print("Available styles:", ", ".join(get_styles()))
    print("\nDemo with untrained model:")
    model = create_model(context_size=4)
    samples = generate_many(model, n=5, prompt="", temperature=0.9)
    for s in samples:
        print("  ", s.replace(".", ""))
