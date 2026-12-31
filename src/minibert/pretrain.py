"""Learn language by filling in blanks. No labels are needed, only text."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .model import BLANK, MiniBERT
from .text import Pieces, films, hide, pad, strips, wiki

TEXTS = {"wiki": wiki, "films": films}
PUZZLES = ["he was born in new [blank] city .", "the ship sank in the atlantic [blank] .", "the war ended in [blank] 1945 .", "the capital of france is [blank] .",
           "the acting was [blank] .", "this is one of the [blank] films i have ever seen .", "the story is slow , [blank] and far too long .", "it made me laugh and [blank] ."]


def blank_loss(model, x, answers):
    hidden = model(x)[answers != -100]  # only the hidden places need a guess
    scores = model.fill_in(hidden)
    target = answers[answers != -100]
    return torch.nn.functional.cross_entropy(scores.float(), target), (scores.argmax(1) == target).float().mean()


@torch.no_grad()
def check(model, data, vocab, device):
    model.eval()
    rng, out = torch.Generator(device).manual_seed(0), []
    for i in range(0, len(data), 128):
        loss, right = blank_loss(model, *hide(data[i:i + 128].to(device), vocab, rng))
        out.append((loss.item(), right.item()))
    model.train()
    return [sum(c) / len(out) for c in zip(*out)]


@torch.no_grad()
def solve(model, pieces, text, top=5):
    model.eval()
    ids = pad([pieces.number(text)]).to(model.words.device)
    share = model.fill_in(model(ids)[ids == BLANK])[0].float().softmax(0)
    share[:3] = 0
    return [[pieces.word(i).strip(), round(share[i].item(), 3)] for i in share.topk(top).indices.tolist()]


def examine(model, pieces, device):
    """How well does it fill in blanks in both kinds of text, and what does it answer to a few puzzles?"""
    return {"blanks_right": {name: round(check(model, strips(read("test"), pieces), len(pieces), device)[1], 4) for name, read in TEXTS.items()},
            "puzzles": {q: solve(model, pieces, q) for q in PUZZLES}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", choices=list(TEXTS), help="what to read: Wikipedia, or film reviews without labels")
    p.add_argument("--steps", type=int, default=8000)
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start, pieces = time.time(), Pieces.load()
    amount = len(strips(wiki("train"), pieces))  # both models read the same amount, so that only the kind of text differs
    train, val = strips(TEXTS[a.text]("train"), pieces)[:amount], strips(TEXTS[a.text]("validation"), pieces)
    print(f"{train.numel():,} word pieces, vocabulary {len(pieces)}, {time.time() - start:.0f}s", flush=True)
    model, rng = MiniBERT(len(pieces)).to(device), torch.Generator(device).manual_seed(0)
    decay = [q for q in model.parameters() if q.dim() > 1]
    step = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": [q for q in model.parameters() if q.dim() == 1], "weight_decay": 0}], 1e-3, betas=(0.9, 0.98))
    plan = torch.optim.lr_scheduler.LambdaLR(step, lambda t: min((t + 1) / 500, 0.02 + 0.98 * (1 + math.cos(math.pi * t / a.steps)) / 2))
    train, start, history = train.to(device), time.time(), []
    for t in range(1, a.steps + 1):
        x, answers = hide(train[torch.randint(len(train), (128,), generator=rng, device=device)], len(pieces), rng)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            loss, _ = blank_loss(model, x, answers)
        step.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step.step()
        plan.step()
        if t % (a.steps // 16) == 0:
            v = check(model, val, len(pieces), device)
            history.append([t, round(loss.item(), 3), round(v[0], 3), round(v[1], 4)])
            print(history[-1], f"{time.time() - start:.0f}s", flush=True)
    counts = torch.bincount(train.flatten(), minlength=len(pieces)).float()
    counts[:3] = 0
    report = {"text": a.text, "word_pieces": train.numel(), "vocabulary": len(pieces), "numbers_learned": sum(q.numel() for q in model.parameters()), "steps": a.steps,
              "seconds": round(time.time() - start), "history": history, "always_guess_the_commonest": round((counts.max() / counts.sum()).item(), 4), **examine(model, pieces, device)}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/pretrain_{a.text}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"settings": model.settings, "state": model.state_dict()}, f"artifacts/{a.text}.pt")
    print({k: v for k, v in report.items() if k not in ("history", "puzzles")})
    for q, guesses in report["puzzles"].items():
        print(q, guesses)


if __name__ == "__main__":
    main()
