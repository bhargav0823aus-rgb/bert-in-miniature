import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import BLANK, FILL, FRONT, SPECIAL
from .tokenizer import BPETokenizer

DATA = Path(os.environ.get("DATA_DIR", "data"))


def wiki(split):
    rows = pd.read_parquet(DATA / f"wikitext_{split}.parquet")["text"]
    return "\n".join(r.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".") for r in rows if len(r) > 40 and not r.strip().startswith("=")).lower()


def spaced(text):
    """Give a review from the web the same style as the labelled ones: lower case, with spaces around punctuation."""
    text = re.sub(r"(\w)(n't|'(?:s|re|ve|ll|d|m))\b", r"\1 \2", re.sub(r"<br\s*/?>", " ", text.lower()))
    return " ".join(re.sub(r'(\.{2,}|--|[.,!?;:()"])', r" \1 ", text).split())


def films(split):
    """Film reviews that nobody has labelled. The last 2,000 are kept aside for checking and testing."""
    t = pd.read_parquet(DATA / "imdb_unlabelled.parquet")["text"].tolist()
    part = {"train": t[:-2000], "validation": t[-2000:-1000], "test": t[-1000:]}[split]
    return "\n".join(map(spaced, part[:12_000] if split == "train" else part))  # more than enough to match Wikipedia


def reviews(split):
    t = pd.read_parquet(DATA / f"sst2_{split}.parquet")
    return t["sentence"].str.strip().str.lower().tolist(), t["label"].to_numpy()


class Pieces:
    """Word pieces, with three extra numbers in front: filler, the front marker and the blank."""

    def __init__(self, tokenizer):
        self.t = tokenizer

    def __len__(self):
        return len(self.t) + SPECIAL

    def number(self, text):
        """A piece includes the space in front of it, so a blank has to swallow that space as well."""
        out = []
        for i, part in enumerate(text.replace(" [blank]", "[blank]").split("[blank]")):
            out += ([BLANK] if i else []) + [k + SPECIAL for k in self.t.encode(part)]
        return out

    def word(self, i):
        return {FILL: "", FRONT: "", BLANK: "____"}.get(i) if i < SPECIAL else self.t.decode([i - SPECIAL])

    @classmethod
    def load(cls, size=6000, path="artifacts/pieces.json"):
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            BPETokenizer.train(wiki("train") + "\n" + "\n".join(reviews("train")[0]), size).save(path)
        return cls(BPETokenizer.load(path))


def pad(rows, longest=128):
    rows = [([FRONT] + r)[:longest] for r in rows]
    width = max(map(len, rows))
    return torch.tensor([r + [FILL] * (width - len(r)) for r in rows])


def hide(ids, vocab, rng, share=0.15):
    """Choose 15% of the pieces to guess. Most become a blank, a few become a random piece, a few stay as they are.

    If they were always blanks, the model would learn nothing about the words that are visible.
    Returns the changed text and the answers (-100 where there is nothing to guess).
    """
    pick = (torch.rand(ids.shape, generator=rng, device=ids.device) < share) & (ids >= SPECIAL)
    answers = torch.where(pick, ids, -100)
    roll = torch.rand(ids.shape, generator=rng, device=ids.device)
    other = torch.randint(SPECIAL, vocab, ids.shape, generator=rng, device=ids.device)
    return torch.where(pick & (roll < 0.8), BLANK, torch.where(pick & (roll > 0.9), other, ids)), answers


def strips(text, pieces, length=127):
    ids = np.array(pieces.number(text))
    n = len(ids) // length
    return torch.tensor(np.c_[np.full(n, FRONT), ids[: n * length].reshape(n, length)])
