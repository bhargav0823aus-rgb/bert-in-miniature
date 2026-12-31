"""Draw the model's guesses for some blanks, and how much pre-training helps."""
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


SHOWN = ["he was born in new [blank] city .", "the war ended in [blank] 1945 .", "the acting was [blank] .", "this is one of the [blank] films i have ever seen ."]
MODELS = {"wiki": ("read Wikipedia", GREEN), "films": ("read film reviews", BLUE)}


def main():
    read = lambda n: json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8"))
    pre, fine = {n: read(f"pretrain_{n}") for n in MODELS}, read("finetune")
    fig, axes = plt.subplots(2, len(SHOWN), figsize=(12, 4.8), sharex=True)
    for row, (n, (label, colour)) in zip(axes, MODELS.items()):
        for ax, text in zip(row, SHOWN):
            words, chances = zip(*pre[n]["puzzles"][text][::-1])
            bars = ax.barh(range(5), [100 * c for c in chances], color=colour, alpha=0.85, height=0.68)
            ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8.5, color="#444")
            ax.set_yticks(range(5), words)
            ax.set_xlim(0, 118)  # the same scale everywhere, so that an unsure guess looks unsure
            ax.set_xticks([0, 50, 100])
            if n == "wiki":
                ax.set_title(textwrap.fill(text.replace("[blank]", "____").replace(" .", ""), 30), fontsize=9.5)
            else:
                ax.set_xlabel("chance (%)")
        row[0].set_ylabel(label, color=colour, fontsize=11, labelpad=10)
    fig.tight_layout()
    fig.savefig("results/blanks.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4), width_ratios=[1, 1.25])
    for i, (n, (label, colour)) in enumerate(MODELS.items()):
        bars = a.bar([g + (i - 0.5) * 0.36 for g in range(2)], [100 * pre[n]["blanks_right"][k] for k in ("wiki", "films")], 0.34, color=colour, label=f"model that {label}")
        a.bar_label(bars, fmt="%.0f%%", padding=2)
    a.set_xticks(range(2), ["Wikipedia", "film reviews"])
    a.set(ylabel="Blanks filled in correctly (%)", xlabel="Text it is tested on", title="Step 1: each model knows what it has read", ylim=(0, 58))
    a.legend(frameon=False, fontsize=9, loc="upper center")
    sizes = list(fine["results"])
    for name, colour in (("after film reviews", BLUE), ("after Wikipedia", GREEN), ("from nothing", GREY)):
        runs = [fine["results"][s][name] for s in sizes]
        mean = [100 * sum(r) / len(r) for r in runs]
        b.plot(range(len(sizes)), mean, marker="o", lw=2.2, color=colour, label=name)
        for i, r in enumerate(runs):
            b.scatter([i] * len(r), [100 * v for v in r], s=13, color=colour, alpha=0.4)
            if name == "after film reviews":
                b.annotate(f"{mean[i]:.0f}%", (i, mean[i]), xytext=(-6, 9), textcoords="offset points", ha="right", fontsize=9.5, color=colour)
    count = [100 * sum(r) / len(r) for r in read("word_counting").values()]
    b.plot(range(len(sizes)), count, marker="s", ms=5, lw=1.6, ls="--", color="#333333", label="plain word counting")
    b.axhline(100 * fine["always_say_positive"], color="#444", lw=1, ls=":")
    b.text(len(sizes) - 1, 100 * fine["always_say_positive"] + 0.7, "guessing", ha="right", fontsize=8.5, color="#444")
    b.set_xticks(range(len(sizes)), [f"{int(s):,}" for s in sizes])
    b.set(xlabel="Labelled examples used", ylabel="Accuracy on new reviews (%)", title="Step 2: judging film reviews", xlim=(-0.25, len(sizes) - 0.75))
    b.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
