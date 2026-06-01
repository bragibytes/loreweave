"""Loreweave — Fantasy name and word data for writers and dungeon masters.

This file contains curated lists of fantasy-flavored words and names.
The goal is to help fiction authors and DMs quickly generate authentic-sounding
names for characters, places, items, spells, and creatures.
"""

from __future__ import annotations

# ============================================================
# FANTASY STYLES — Curated for writers & tabletop gamers
# ============================================================

STYLES = {
    "elven": [
        # Core elven names (graceful, vowel-rich, melodic)
        "aelin", "thalor", "sylvara", "caelyth", "lirael", "elorian", "nythara",
        "faelar", "ithilwen", "caladrel", "seraphine", "aeloria", "thandor",
        "lyrielle", "galadorn", "silvyr", "arandor", "valyria", "celenwe",
        "mithraen", "lorianth", "aelwyn", "syldor", "nethara", "eowyn",
        "galadriel", "legolas", "arwen", "elrond", "celeborn", "thranduil",
        "vanyar", "noldor", "sindar", "quendi", "lothlorien", "rivendell",
        "mithrandir", "glorfindel", "earendil", "idril", "nimrodel",
        "finrod", "turgon", "fingolfin", "fingon", "maedhros", "maglor",
        "celegorm", "caranthir", "curufin", "amrod", "amras",
        "aerin", "amariel", "anarion", "anduril", "aragorn", "arathorn",
        "barahir", "beleg", "beren", "celebrimbor", "cirdan", "daeron",
        "denethor", "edrahil", "egalmoth", "elegost", "elladan", "elrohir",
        "elwing", "erestor", "faramir", "finduilas", "gildor", "gilgalad",
        "gimli", "glorfindel", "haldir", "haleth", "huan", "hurin",
        "isildur", "luthien", "mablung", "maeglin", "melian", "morgoth",
        "nienor", "orodreth", "saeros", "thingol", "tuor", "turin",
        "ungoliant", "voronwe",
    ],
    "dwarven": [
        "thrain", "borin", "durak", "gromm", "kargan", "thorek", "brundar",
        "morgrim", "dwalin", "barrak", "thulgrim", "gunnar", "skar", "rurik",
        "hargan", "durn", "baldur", "thorim", "grimnir", "keldorn", "brog",
        "stoutarm", "ironfoot", "stonehelm", "deepdelve", "hammerfall",
        "bofur", "bombur", "gloin", "oin", "fili", "kili", "balin",
        "dori", "nori", "ori", "thorin", "dis", "durin", "narvi",
        "fundin", "gror", "nain", "dain", "brand", "bard", "girion",
        "azaghal", "telchar", "gamil", "zirak", "sigin", "baraz",
        "bundushathur", "khazad", "mazarbul", "erebor", "moria",
    ],
    "dark": [
        "malachar", "vorgath", "zareth", "morvath", "sylas", "draven", "kaine",
        "ravak", "mordecai", "tharion", "vex", "nyctar", "azrael", "sable",
        "korvath", "dreadmoor", "nightwhisper", "bloodthorn", "shadowmere",
        "grimwald", "voidreaver", "ashen", "ravenor", "ebonheart",
        "sauron", "saruman", "gollum", "witchking", "nazgul", "balrog",
        "gothmog", "harad", "umbar", "angmar", "minasmorgul", "barad",
        "dur", "mordor", "isengard", "orthanc", "fangorn", "helmsdeep",
        "blackgate", "cirith", "ungol", "minas", "tirith", "osgiliath",
        "dol", "guldur", "khazad", "dum", "erech", "lossarnach",
        "drak", "zulk", "vash", "krul", "thar", "vexar", "nagrand",
    ],
    "arcane": [
        "altheron", "velarion", "mystara", "orion", "celestia", "arcanum",
        "solara", "zephyrion", "astral", "luminar", "etheria", "nexus",
        "aether", "quill", "rune", "sigil", "glyph", "astrum", "chronos",
        "void", "prism", "emberweave", "starveil", "dreamweft",
        "elminster", "mordenkainen", "raistlin", "fistandantilus",
        "dalamar", "tasslehoff", "caramon", "kitiara", "tanis",
        "riverwind", "goldmoon", "sturm", "flint", "laurana",
        "gilthanas", "silvara", "berem", "jasper", "steel",
        "archmage", "archon", "astral", "celestial", "ethereal",
        "planar", "astral", "abjuration", "conjuration", "divination",
        "enchantment", "evocation", "illusion", "necromancy", "transmutation",
    ],
    "places": [
        "eldoria", "silverwood", "dragonspine", "whisperwind", "ironhold",
        "shadowfen", "starfall", "ravencrest", "thornwood", "frostspire",
        "emberfall", "mistyvale", "stonehaven", "nightbloom", "crystaldeep",
        "ashenmoor", "goldengrove", "stormwatch", "dawnspire", "blackreach",
        "wyrmwood", "halcyon", "evermoor", "sylvanor", "grimhold",
        "rivendell", "lothlorien", "mirkwood", "fangorn", "rohan",
        "gondor", "mordor", "isengard", "shire", "bree", "edoras",
        "minastirith", "helmsdeep", "osgiliath", "erebor", "moria",
        "khazaddum", "numenor", "harad", "umbar", "angmar", "forodwaith",
        "rhun", "dunland", " Lossoth", "doriath", "nargothrond",
        "gondolin", "menegroth", "belegost", "nogrod", "thangorodrim",
    ],
    "orcish": [
        "grommash", "kargath", "thok", "mograk", "zug", "blacktooth",
        "skullsplitter", "bloodfist", "ironjaw", "warg", "grimgor", "azog",
        "grok", "murk", "snarl", "krag", "vile", "brute", "cragjaw",
        "bonegnawer", "darkscar", "gutripper", "stormfury", "warhowl",
        "garn", "thoktar", "murgol", "krull", "vashnak", "durgash",
        "morgash", "thrag", "gorbag", "shagrat", "ugluk", "mauhur",
        "snaga", "lurtz", "ugl", "bolg", "azog", "golfimbul",
        "yazneg", "narzug", "fimbul", "gothmog", "boldog",
    ],
}

# A rich combined list (used when user doesn't pick a specific style)
FANTASY_WORDS = []
for words in STYLES.values():
    FANTASY_WORDS.extend([w.lower() for w in words])

# Add some extra flavorful general fantasy words
FANTASY_WORDS.extend([
    w.lower() for w in [
        "aeloria", "bryn", "caer", "duskwhisper", "ebon", "fey", "glimmer",
        "hollow", "ivory", "jewel", "kestrel", "lumen", "moonshadow", "nightingale",
        "obsidian", "phoenix", "quill", "raven", "silver", "thorn", "umbra",
        "vale", "whisper", "yew", "zephyr", "ashen", "blight", "cinder",
        "drake", "elder", "flameheart", "gale", "hallowed", "ironwood",
    ]
])


def get_styles() -> list[str]:
    """Return list of available fantasy styles."""
    return list(STYLES.keys())


def build_corpus(style: str | None = None) -> str:
    """Build the training string for a given style (or all styles if None)."""
    if style and style in STYLES:
        words = [w.lower() for w in STYLES[style]]
    else:
        words = [w.lower() for w in FANTASY_WORDS]

    # Join with "." so the model learns word boundaries
    return ".".join(words) + "."


def get_vocab(corpus: str | None = None) -> tuple[list[str], dict[str, int], dict[int, str]]:
    if corpus is None:
        corpus = build_corpus()
    chars = sorted(list(set(corpus)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def build_dataset(context_size: int = 4, style: str | None = None):
    """Create training examples for next-character prediction."""
    corpus = build_corpus(style)
    _, stoi, _ = get_vocab(corpus)

    import numpy as np
    X, Y = [], []
    context = [0] * context_size

    for ch in corpus:
        ix = stoi[ch]
        X.append(list(context))
        Y.append(ix)
        context = context[1:] + [ix]

    return np.array(X), np.array(Y)


def describe(style: str | None = None) -> str:
    if style and style in STYLES:
        words = STYLES[style]
        corpus = build_corpus(style)
        return (
            f"Loreweave '{style}' style: {len(words)} names, "
            f"{len(corpus)} chars, vocab size = {len(get_vocab(corpus)[0])}"
        )
    else:
        corpus = build_corpus()
        chars, _, _ = get_vocab(corpus)
        return (
            f"Loreweave fantasy corpus: {len(FANTASY_WORDS)} names across "
            f"{len(STYLES)} styles, {len(corpus)} chars total, "
            f"vocab size = {len(chars)}"
        )


if __name__ == "__main__":
    print("Available styles:", ", ".join(get_styles()))
    print()
    for style in get_styles():
        print(describe(style))
    print()
    print("Mixed fantasy corpus:", describe())
