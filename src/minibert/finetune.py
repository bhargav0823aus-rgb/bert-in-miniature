"""Teach the model to judge film reviews, starting from nothing, from Wikipedia or from unlabelled film reviews."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .groups import group_by_sentence
from .model import MiniBERT
from .text import Pieces, pad, reviews


@torch.no_grad()
def right(model, rows, y, device):
    model.eval()
    order, out = sorted(range(len(rows)), key=lambda i: len(rows[i])), np.zeros(len(rows), bool)
    for i in range(0, len(rows), 512):
        pick = order[i:i + 512]
        out[pick] = model.classify(pad([rows[j] for j in pick]).to(device)).argmax(1).cpu().numpy() == y[pick]
    model.train()
    return out


def teach(pretrained, rows, y, check, check_y, seed, device, settings, rounds, rate, size=32):
    """The best round is chosen on held-back sentences, in the same way for every starting point."""
    torch.manual_seed(seed)
    rng, model = np.random.default_rng(seed), MiniBERT(**settings).to(device)
    if pretrained is not None:
        model.load_state_dict(pretrained)
    steps = rounds * (len(rows) // size + 1)
    step = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(step, lambda t: min((t + 1) / (0.1 * steps + 1), max(0.0, (steps - t) / (0.9 * steps))))
    best = (0, None)
    for _ in range(rounds):
        order = rng.permutation(len(rows))
        for i in range(0, len(order), size):
            pick = order[i:i + size]
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model.classify(pad([rows[j] for j in pick]).to(device)).float(), torch.tensor(y[pick], device=device))
            step.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            step.step()
            plan.step()
        score = right(model, check, check_y, device).mean()
        if score > best[0]:
            best = (score, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model


def split(texts, aside=350):
    """Keep some whole sentences aside for checking, with all their snippets. Returns (training rows, checking rows)."""
    group, rng = np.array(group_by_sentence(texts)), np.random.default_rng(0)
    held = np.isin(group, rng.permutation(group.max() + 1)[:aside])
    return np.flatnonzero(~held), np.flatnonzero(held)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pieces, saved = Pieces.load(), {name: torch.load(f"artifacts/{name}.pt", map_location=device) for name in ("wiki", "films")}
    starts = {"from nothing": None, "after Wikipedia": saved["wiki"]["state"], "after film reviews": saved["films"]["state"]}
    texts, y = reviews("train")
    test, test_y = reviews("validation")
    rows, test = [pieces.number(t) for t in texts], [pieces.number(t) for t in test]
    train, check = split(texts)
    report, start = {"check": len(check), "test_sentences": len(test), "always_say_positive": round(float(test_y.mean()), 4), "results": {}}, time.time()
    for n, rounds in ((100, 15), (1000, 8), (10_000, 4)):
        for name, state in starts.items():
            scores = []
            for seed in range(3):
                pick = np.random.default_rng(seed).permutation(train)[:n]
                model = teach(state, [rows[i] for i in pick], y[pick], [rows[i] for i in check], y[check], seed, device, saved["wiki"]["settings"], rounds, 2e-4 if state else 3e-4)
                scores.append(round(float(right(model, test, test_y, device).mean()), 4))
            report["results"].setdefault(str(n), {})[name] = scores
            print(n, name, scores, f"{time.time() - start:.0f}s", flush=True)
            Path("results/finetune.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
