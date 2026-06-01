"""
Traditional (non-neural) fantasy name generator for Loreweave.

This produces high-quality, varied names suitable for writers and DMs.
The neural network version is available as an experimental bonus.
"""

import random
from .data import STYLES, get_styles


# Syllable tables tuned for each fantasy culture.
# These are deliberately high-quality and hand-curated for good results.
SYLLABLES = {
    "elven": {
        "start": ["ael", "thal", "syl", "lyr", "ael", "ith", "cal", "ser", "gal", "lor", "mith", "cel", "nyth", "fael", "sil", "aran", "val", "eow", "fin", "tur", "mel", "ber", "el", "ar", "loth", "riv", "glor", "fin", "ear", "id", "nim"],
        "mid": ["an", "or", "ar", "el", "il", "en", "yn", "we", "rel", "dor", "ion", "wen", "iel", "yth", "ond", "ith", "ael", "and", "rod", "las", "dil", "hir", "gal", "find", "glor", "fin"],
        "end": ["iel", "or", "as", "en", "eth", "wyn", "rel", "dor", "ion", "wen", "elle", "yth", "ond", "ar", "il", "ael", "and", "iel", "as", "on", "ir", "dil", "hir", "we", "las"],
    },
    "dwarven": {
        "start": ["thra", "bor", "dur", "grom", "kar", "thor", "brun", "mor", "dwal", "bar", "thul", "gun", "skar", "rur", "har", "dur", "bal", "grim", "kel", "bro", "stout", "iron", "stone", "deep", "ham", "bof", "bom", "glo", "oi", "fil", "kil", "bal", "dor", "nor", "ori", "thor"],
        "mid": ["in", "ak", "grim", "gan", "ek", "ul", "dar", "rik", "ag", "n", "ir", "un", "or", "im", "ald", "ur", "in", "grim", "nar"],
        "end": ["in", "ak", "grim", "gan", "ek", "ul", "dar", "rik", "ag", "n", "ir", "un", "or", "im", "ald", "ur", "in", "grim", "nar", "arm", "foot", "helm", "delve", "fall"],
    },
    "dark": {
        "start": ["mal", "vor", "zar", "mor", "syl", "drav", "kain", "rav", "mord", "thar", "vex", "nyct", "azr", "sab", "kor", "dread", "night", "blood", "shad", "grim", "void", "ash", "rav", "ebon"],
        "mid": ["ach", "ath", "eth", "or", "ak", "av", "ec", "ar", "ed", "ir", "on", "ul", "ag", "or", "ith", "moor", "whisp", "thorn", "mere", "wald", "reav"],
        "end": ["ar", "ath", "eth", "or", "ak", "av", "ec", "ar", "ed", "ir", "on", "ul", "ag", "or", "ith", "moor", "whisp", "thorn", "mere", "wald", "reav", "heart", "scar", "blade"],
    },
    "arcane": {
        "start": ["alth", "vel", "myst", "or", "cel", "arc", "sol", "zeph", "astr", "lum", "eth", "nex", "aeth", "quill", "run", "sig", "gly", "astr", "chron", "void", "pris", "emb", "star", "dream"],
        "mid": ["er", "ar", "ion", "el", "ara", "an", "yr", "on", "al", "in", "eth", "um", "or", "is", "weav", "veil", "weft"],
        "end": ["on", "ar", "ion", "el", "ara", "an", "yr", "on", "al", "in", "eth", "um", "or", "is", "weav", "veil", "weft", "mage", "arch", "star", "light"],
    },
    "places": {
        "start": ["eld", "sil", "drag", "whisp", "iron", "shad", "star", "raven", "thorn", "frost", "emb", "mist", "stone", "night", "crys", "ash", "gold", "storm", "dawn", "black", "wyrm", "halc", "ever", "syl", "grim"],
        "mid": ["or", "ver", "on", "wood", "fen", "fall", "crest", "spire", "vale", "bloom", "deep", "moor", "grove", "watch", "reach", "hold", "moor", "spire"],
        "end": ["ia", "wood", "spine", "wind", "hold", "fen", "fall", "crest", "wood", "spire", "fall", "vale", "haven", "bloom", "deep", "moor", "grove", "watch", "spire", "reach", "wood", "yon", "moor", "hold"],
    },
    "orcish": {
        "start": ["grom", "kar", "thok", "mog", "zug", "black", "skull", "blood", "iron", "war", "grim", "az", "grok", "murk", "snarl", "krag", "vile", "brute", "crag", "bone", "dark", "gut", "storm", "war"],
        "mid": ["mash", "gath", "tar", "rak", "tooth", "split", "fist", "jaw", "g", "or", "ag", "ul", "ash", "gol", "bag", "rat", "luk", "hur", "nag", "lurt", "bol", "gol", "fim", "bold"],
        "end": ["ash", "gath", "tar", "rak", "tooth", "split", "fist", "jaw", "g", "or", "ag", "ul", "ash", "gol", "bag", "rat", "luk", "hur", "nag", "lurt", "bol", "gol", "fim", "bold", "howl", "ripper", "scar", "fury"],
    },
}


def generate_traditional(style: str | None = None, count: int = 10, prompt: str = "", seed: int | None = None) -> list[str]:
    """
    Generate high-quality fantasy names using syllable combination.
    This is the reliable engine for writers and DMs.
    """
    if seed is not None:
        random.seed(seed)

    if style is None or style not in SYLLABLES:
        # Pick a random style if none specified
        style = random.choice(list(SYLLABLES.keys()))

    syl = SYLLABLES[style]
    results = []

    for _ in range(count):
        # 2 or 3 syllables
        num_syl = random.choice([2, 2, 2, 3, 3])

        parts = []
        if prompt:
            parts.append(prompt.lower())

        if num_syl >= 1:
            parts.append(random.choice(syl["start"]))
        if num_syl >= 2:
            parts.append(random.choice(syl["mid"]))
        if num_syl >= 3:
            parts.append(random.choice(syl["end"]))

        name = "".join(parts).capitalize()

        # Light cleanup
        name = name.replace("..", ".").strip(".")
        if len(name) < 3:
            name = random.choice(syl["start"]).capitalize() + random.choice(syl["end"])

        results.append(name)

    return results


def get_traditional_styles() -> list[str]:
    return list(SYLLABLES.keys())
