"""loreweave.model

Tiny from-scratch neural net used by Loreweave to generate fantasy names.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Any

from .data import get_vocab, build_corpus


@dataclass
class CharMLPConfig:
    vocab_size: int = 27          # . + a-z
    context_size: int = 4
    embed_dim: int = 16
    hidden_dim: int = 72
    # Increased capacity to handle richer fantasy name data (elvish, dwarven, etc.)


class CharMLP:
    """Tiny autoregressive character-level language model.
    
    Fully hand-written forward + backward passes. No magic.
    """

    def __init__(self, config: CharMLPConfig | None = None, seed: int = 42):
        self.config = config or CharMLPConfig()
        self.rng = np.random.default_rng(seed)
        
        C = self.config
        # --- Parameters ---
        # Embedding table: each character gets a learned vector
        self.embed = self.rng.normal(0, 0.1, size=(C.vocab_size, C.embed_dim)).astype(np.float32)
        
        # First linear: (context * embed) -> hidden
        fan_in = C.context_size * C.embed_dim
        self.W1 = self.rng.normal(0, (2.0 / fan_in) ** 0.5, size=(fan_in, C.hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(C.hidden_dim, dtype=np.float32)
        
        # Output linear: hidden -> vocab (logits)
        self.W2 = self.rng.normal(0, (2.0 / C.hidden_dim) ** 0.5, size=(C.hidden_dim, C.vocab_size)).astype(np.float32)
        self.b2 = np.zeros(C.vocab_size, dtype=np.float32)
        
        # Cache for backward (populated during forward)
        self._cache: dict[str, Any] = {}
        
        # Gradients (same shape as params, zeroed each step)
        self._zero_grad()
    
    def _zero_grad(self):
        """Reset all gradients to zero."""
        self.d_embed = np.zeros_like(self.embed)
        self.d_W1 = np.zeros_like(self.W1)
        self.d_b1 = np.zeros_like(self.b1)
        self.d_W2 = np.zeros_like(self.W2)
        self.d_b2 = np.zeros_like(self.b2)
    
    def parameters(self) -> list[np.ndarray]:
        """Return list of all trainable parameter arrays (for optimizer)."""
        return [self.embed, self.W1, self.b1, self.W2, self.b2]
    
    def named_parameters(self) -> list[tuple[str, np.ndarray]]:
        return [
            ("embed", self.embed),
            ("W1", self.W1), ("b1", self.b1),
            ("W2", self.W2), ("b2", self.b2),
        ]
    
    def forward(self, idx: np.ndarray) -> np.ndarray:
        """Forward pass.
        
        Args:
            idx: (B, T) integer array of character indices, T = context_size
            
        Returns:
            logits: (B, vocab_size)
        """
        B, T = idx.shape
        C = self.config
        assert T == C.context_size, f"Expected context {C.context_size}, got {T}"
        
        # 1. Embedding lookup
        # emb: (B, T, embed_dim)
        emb = self.embed[idx]
        
        # 2. Flatten for the MLP
        # x: (B, T * embed_dim)
        x = emb.reshape(B, -1)
        
        # 3. Hidden layer
        h = x @ self.W1 + self.b1          # (B, hidden)
        h_act = np.tanh(h)                 # (B, hidden)
        
        # 4. Output logits
        logits = h_act @ self.W2 + self.b2 # (B, vocab)
        
        # Save everything we need for a clean backward pass
        self._cache = {
            "idx": idx,
            "emb": emb,
            "x": x,
            "h": h,
            "h_act": h_act,
            "logits": logits,
        }
        return logits
    
    def backward(self, dlogits: np.ndarray):
        """Manual backpropagation.
        
        Args:
            dlogits: (B, vocab) gradient of loss w.r.t. the logits.
                     For cross-entropy + softmax this is simply (probs - onehot_targets).
        """
        self._zero_grad()
        
        idx = self._cache["idx"]
        emb = self._cache["emb"]
        x = self._cache["x"]
        h = self._cache["h"]
        h_act = self._cache["h_act"]
        B = idx.shape[0]
        
        # === Output layer gradients ===
        # dlogits already given
        self.d_W2 = h_act.T @ dlogits / B          # average over batch
        self.d_b2 = dlogits.sum(axis=0) / B
        d_h_act = dlogits @ self.W2.T
        
        # === Tanh ===
        # d(tanh)/dh = 1 - tanh(h)^2
        d_h = d_h_act * (1 - np.tanh(h) ** 2)
        
        # === Hidden layer ===
        self.d_W1 = x.T @ d_h / B
        self.d_b1 = d_h.sum(axis=0) / B
        d_x = d_h @ self.W1.T
        
        # === Embedding gradients (scatter add) ===
        # d_x has shape (B, T*embed). We need to reshape back to (B, T, embed)
        d_emb = d_x.reshape(emb.shape)
        
        # Now scatter the gradients into the embedding table.
        # For every (b, t) position, we add d_emb[b,t] into self.d_embed[ idx[b,t] ]
        np.add.at(self.d_embed, idx, d_emb)
        
        # Note: we do NOT divide by B here because the embedding rows are shared
        # across many positions in the batch; the averaging happens naturally
        # because multiple examples touch the same rows.
    
    def loss_and_grad(self, idx: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute cross-entropy loss + the gradient w.r.t. logits in one shot.
        
        This is the numerically stable way to do softmax + NLL.
        Returns (loss, dlogits) where dlogits can be fed straight into backward().
        """
        logits = self.forward(idx)                    # (B, V)
        
        # Softmax in a stable way
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits - logits_max)
        probs = exp / np.sum(exp, axis=1, keepdims=True)   # (B, V)
        
        # Negative log likelihood
        B = idx.shape[0]
        correct_logprobs = -np.log(probs[np.arange(B), targets] + 1e-10)
        loss = correct_logprobs.mean()
        
        # Gradient of cross-entropy w.r.t. logits (the beautiful simplification)
        dlogits = probs.copy()
        dlogits[np.arange(B), targets] -= 1.0
        dlogits /= B
        
        return float(loss), dlogits
    
    def __call__(self, idx: np.ndarray) -> np.ndarray:
        return self.forward(idx)
    
    def num_params(self) -> int:
        return sum(p.size for p in self.parameters())


# ------------------------------------------------------------------
# Small Adam optimizer (hand-written, no torch.optim)
# ------------------------------------------------------------------

class Adam:
    """Adam optimizer with bias correction. Works on any list of numpy arrays."""
    
    def __init__(self, params: list[np.ndarray], lr: float = 0.01, 
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.t = 0
        # Per-parameter moment buffers
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
    
    def step(self, grads: list[np.ndarray]):
        """Perform one Adam update given list of gradients (same order as params)."""
        self.t += 1
        beta1, beta2 = self.betas
        
        for i, (p, g, m, v) in enumerate(zip(self.params, grads, self.m, self.v)):
            m[:] = beta1 * m + (1 - beta1) * g
            v[:] = beta2 * v + (1 - beta2) * (g * g)
            
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
    
    def zero_grad(self):
        # We zero grads on the model side usually
        pass


def create_model(context_size: int = 4, seed: int = 1337) -> CharMLP:
    """Factory that wires up everything using our fantasy corpus."""
    _, stoi, _ = get_vocab()
    cfg = CharMLPConfig(
        vocab_size=len(stoi),
        context_size=context_size,
        embed_dim=16,
        hidden_dim=72,
    )
    return CharMLP(cfg, seed=seed)


if __name__ == "__main__":
    model = create_model(context_size=4)
    print(f"Created CharMLP with {model.num_params():,} parameters")
    print("Parameters:", [name for name, _ in model.named_parameters()])
    
    # Smoke test forward + loss
    from .data import build_dataset
    X, Y = build_dataset(context_size=4)
    Xb, Yb = X[:16], Y[:16]
    
    loss, dlogits = model.loss_and_grad(Xb, Yb)
    print(f"Initial loss (random model): {loss:.4f}")
    
    model.backward(dlogits)
    print("Backward pass succeeded. Sample grad norms:")
    for name, g in [("W1", model.d_W1), ("W2", model.d_W2), ("embed", model.d_embed)]:
        print(f"  {name}: {np.linalg.norm(g):.4f}")
