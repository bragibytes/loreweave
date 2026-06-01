"""Loreweave — Fantasy name and word generator for writers and dungeon masters.

Built from scratch as a simple, controllable tool for fiction authors
and tabletop game masters who need authentic-sounding fantasy names.
"""

__version__ = "0.2.0"

from .model import CharMLP, CharMLPConfig, create_model
from .generate import sample, generate_many, load_trained_model, save_model
from .data import build_corpus, build_dataset, get_vocab, describe, get_styles
from .engine import Value, MLP as AutogradMLP
