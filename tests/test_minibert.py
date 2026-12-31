import torch

from minibert.finetune import split
from minibert.model import BLANK, FILL, FRONT, SPECIAL, Block, MiniBERT, Norm
from minibert.text import Pieces, hide, pad, spaced
from minibert.tokenizer import BPETokenizer


def small(size=16):
    torch.manual_seed(0)
    return MiniBERT(30, size, 2, 2, 20, drop=0.0)


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    b, other = Block(16, 4, 0.0), torch.nn.MultiheadAttention(16, 4, batch_first=True)
    with torch.no_grad():
        other.in_proj_weight.copy_(torch.cat([b.ask.w.T, b.answer.w.T, b.tell.w.T]))
        other.in_proj_bias.zero_()
        other.out_proj.weight.copy_(b.join.w.T), other.out_proj.bias.zero_()
    x, real = torch.randn(2, 6, 16), torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    mine, theirs = b.attention(x, real), other(x, x, x, key_padding_mask=~real)[0]
    assert torch.allclose(mine[real], theirs[real], atol=1e-5)


def test_norm_matches_pytorch():
    x = torch.randn(3, 5, 16) * 4
    assert torch.allclose(Norm(16)(x), torch.nn.functional.layer_norm(x, (16,)), atol=1e-5)


def test_it_reads_in_both_directions():
    model, ids = small().eval(), torch.randint(SPECIAL, 30, (1, 8))
    changed = ids.clone()
    changed[0, 7] = (ids[0, 7] - SPECIAL + 1) % (30 - SPECIAL) + SPECIAL
    assert not torch.allclose(model(ids)[:, 0], model(changed)[:, 0])  # the last word changes what the first position knows


def test_filler_changes_nothing():
    model, rows = small().eval(), [[5, 6, 7], [5, 6, 7, 8, 9, 10, 11]]
    assert torch.allclose(model.classify(pad(rows[:1])), model.classify(pad(rows))[:1], atol=1e-5)


def test_hiding():
    ids = torch.randint(SPECIAL, 30, (200, 100))
    ids[:, 0], ids[:, 90:] = FRONT, FILL
    x, answers = hide(ids, 30, torch.Generator().manual_seed(0))
    pick = answers != -100
    share = pick.sum() / (ids >= SPECIAL).sum()
    assert abs(share - 0.15) < 0.01 and (answers[pick] == ids[pick]).all() and (x[~pick] == ids[~pick]).all()
    assert abs((x[pick] == BLANK).float().mean() - 0.8) < 0.03 and not pick[:, 0].any() and not pick[:, 90:].any()


def made_up(n, rng):
    """A made-up language in which piece k is always followed by k + 1, so every blank can be solved."""
    return (torch.randint(0, 27, (n, 1), generator=rng) + torch.arange(10)) % 27 + SPECIAL


def test_learns_to_fill_in_blanks():
    """Judged by 500 new sentences. The loss of a single training batch jumps around too much for that."""
    model, rng = small(32), torch.Generator().manual_seed(0)
    step = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(500):
        x, answers = hide(made_up(64, rng), 30, rng)
        scores = model.fill_in(model(x)[answers != -100])
        loss = torch.nn.functional.cross_entropy(scores, answers[answers != -100])
        step.zero_grad()
        loss.backward()
        step.step()
    x, answers = hide(made_up(500, rng), 30, rng)
    with torch.no_grad():
        guess = model.fill_in(model(x)[answers != -100]).argmax(-1)
    right = (guess == answers[answers != -100]).float().mean()
    # From 12 different starts, a working model got between 62% and 92%. One that cannot look at its neighbours got 14% at most.
    assert right > 0.4, f"only {right:.0%} of the blanks are right"


def test_web_reviews_get_the_same_style_as_the_labelled_ones():
    assert spaced("It's GREAT!<br /><br />I didn't sleep... (really)") == "it 's great ! i did n't sleep ... ( really )"


def test_snippets_of_one_sentence_stay_together():
    sentences = [f"film {c} was a truly {d} thing" for c, d in zip("abcdefghij", "klmnopqrst")]
    texts = sentences + [s.split(" was ")[0] for s in sentences] + [s.split(" a truly ")[1] for s in sentences]
    train, check = split(texts, aside=3)
    assert len(check) == 9 and {i % 10 for i in check}.isdisjoint(i % 10 for i in train)


def test_pieces():
    p = Pieces(BPETokenizer.train("the cat sat on the mat " * 20, 270))
    ids = p.number("the [blank] sat")
    assert BLANK in ids and "".join(p.word(i) for i in ids if i != BLANK) == "the sat" and min(i for i in ids if i != BLANK) >= SPECIAL
    whole = p.number("the cat sat")
    assert ids[0] == whole[0] and ids[-1] == whole[-1]  # a blank must leave the pieces around it as they were
