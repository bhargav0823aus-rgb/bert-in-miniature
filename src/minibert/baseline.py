"""A reality check: how far does plain word counting get with the same labelled examples?

This is logistic regression on words and pairs of words. I build it by hand in sentiment-analysis-using-logistic-regression, so here I use scikit-learn.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from .finetune import split
from .text import reviews


def main():
    texts, y = reviews("train")
    test, test_y = reviews("validation")
    train, _ = split(texts)
    results = {}
    for n in (100, 1000, 10_000):
        for seed in range(3):
            pick = np.random.default_rng(seed).permutation(train)[:n]  # exactly the examples that BERT gets
            count = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", binary=True)
            x = count.fit_transform([texts[i] for i in pick])
            model = LogisticRegression(max_iter=2000).fit(x, y[pick])
            results.setdefault(str(n), []).append(round(float(model.score(count.transform(test), test_y)), 4))
        print(n, results[str(n)])
    Path("results/word_counting.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
