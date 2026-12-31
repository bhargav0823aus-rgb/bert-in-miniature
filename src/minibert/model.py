"""A small BERT: a stack of blocks in which every word can look at every other word, before and after it.

PyTorch supplies tensors and gradients. Attention, layer norm and the blocks are written out here. I build each of
these parts step by step in building-a-transformer-by-hand.
"""
import math

import torch
from torch import nn

FILL, FRONT, BLANK, SPECIAL = 0, 1, 2, 3  # the first real word piece is number 3


class Table(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.randn(n_in, n_out) * 0.02), nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.w + self.b


class Norm(nn.Module):
    """Give every word's numbers an average of 0 and a spread of 1, then let the model rescale them."""

    def __init__(self, size):
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(size)), nn.Parameter(torch.zeros(size))

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5) * self.scale + self.shift


class Block(nn.Module):
    """First every word gathers information from the others (attention). Then it thinks about it alone (two tables)."""

    def __init__(self, size, heads, drop):
        super().__init__()
        self.heads, self.norm1, self.norm2 = heads, Norm(size), Norm(size)
        self.ask, self.answer, self.tell, self.join = (Table(size, size) for _ in range(4))
        self.up, self.down, self.drop = Table(size, 4 * size), Table(4 * size, size), nn.Dropout(drop)

    def attention(self, x, real):
        n, t, d = x.shape
        q, k, v = (f(x).view(n, t, self.heads, d // self.heads).transpose(1, 2) for f in (self.ask, self.answer, self.tell))
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)
        share = scores.masked_fill(~real[:, None, None, :], -1e4).softmax(-1)  # look at everything except filler
        return self.join((self.drop(share) @ v).transpose(1, 2).reshape(n, t, d))

    def forward(self, x, real):
        x = x + self.drop(self.attention(self.norm1(x), real))
        return x + self.drop(self.down(torch.nn.functional.gelu(self.up(self.norm2(x)))))


class MiniBERT(nn.Module):
    def __init__(self, vocab, size=256, layers=4, heads=4, longest=128, drop=0.1, classes=2):
        super().__init__()
        self.settings = dict(vocab=vocab, size=size, layers=layers, heads=heads, longest=longest, drop=drop, classes=classes)
        self.words, self.places = nn.Parameter(torch.randn(vocab, size) * 0.02), nn.Parameter(torch.randn(longest, size) * 0.02)
        self.blocks, self.norm, self.drop = nn.ModuleList(Block(size, heads, drop) for _ in range(layers)), Norm(size), nn.Dropout(drop)
        for b in self.blocks:
            b.join.w.data /= math.sqrt(2 * layers)
            b.down.w.data /= math.sqrt(2 * layers)
        self.guess, self.guess_bias = Table(size, size), nn.Parameter(torch.zeros(vocab))
        self.decide = Table(size, classes)

    def forward(self, ids):
        x, real = self.drop(self.words[ids] + self.places[: ids.shape[1]]), ids != FILL
        for block in self.blocks:
            x = block(x, real)
        return self.norm(x)

    def fill_in(self, hidden):
        """Scores for every word piece. The word table is used a second time, to turn numbers back into words."""
        return torch.nn.functional.gelu(self.guess(hidden)) @ self.words.T + self.guess_bias

    def classify(self, ids):
        """Average the numbers of all words, and decide from that. Filler does not count."""
        real = (ids != FILL)[..., None]
        return self.decide(self.drop((self(ids) * real).sum(1) / real.sum(1)))
