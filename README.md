# BERT in Miniature

<!-- series -->
*Project 17 of 20 in my NLP from scratch series. Previous: [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention) · next: [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less)*
<!-- /series -->

*The ship sank in the Atlantic ____.*

You filled that in without thinking. To solve millions of puzzles like this one, you need grammar, vocabulary and some knowledge of the world. That is how **BERT** learns language: it hides words and guesses them. Nobody has to label anything.

This project builds a small BERT from scratch and lets it practise on text without labels. Then it answers a practical question: **does that practice help on a real task, and does it matter what the model has read?** The short answer: it helps, but only if the model has read about the right subject.

![Two steps](images/how-it-works.png)

## How it works

### The puzzle

15% of the word pieces are chosen. The model has to guess what they were:

| Share of the chosen pieces | What happens | Example |
|---|---|---|
| 80% | becomes a blank | the ship sank in the atlantic ____ |
| 10% | becomes a random piece | the ship sank in the atlantic **banana** |
| 10% | stays as it is | the ship sank in the atlantic ocean |

Why not blank them all? Later, on a real task, there are no blanks at all. A model that had only ever thought about blanks would have learned little about the words it can see.

### Reading in both directions

A GPT reads from left to right, because it has to predict what comes next. BERT is allowed to look at both sides:

![Who can look at whom](images/both-sides.png)

Think of *bank*. In "he sat in the bank **and waited for his loan**", the words that settle the meaning come afterwards. In the code, the difference is one line. A GPT hides everything to the right. This model hides only the filler at the end of short texts:

```python
share = scores.masked_fill(~real[:, None, None, :], -1e4).softmax(-1)
```

### Learning a task afterwards

To judge film reviews, I average the numbers of all words, add one small layer that turns the average into *positive* or *negative*, and train everything a little further. The original BERT reads its summary from the first position, which it had trained with a second puzzle (*do these two sentences belong together?*). I left that puzzle out, so I use the average.

The parts are in [model.py](src/minibert/model.py) (the network), [text.py](src/minibert/text.py) (the texts and the hiding), [pretrain.py](src/minibert/pretrain.py) and [finetune.py](src/minibert/finetune.py). Tests check that the attention and the layer norm match PyTorch's own.

## What you read is what you know

I trained the same model twice, from the same random start. One read **Wikipedia**. The other read **film reviews** that nobody had labelled. Both read the same amount, about two million words.

![What each model answers](results/blanks.png)

| Puzzle | Read Wikipedia | Read film reviews |
|---|---|---|
| the ship sank in the atlantic ____ | **ocean 65%**, coast 8% | city 24%, park 2% |
| the war ended in ____ 1945 | **march 10%, january 9%**, april 8% | the 60%, a 8% |
| he was born in new ____ city | **york 96%** | **york 99%** |
| the acting was ____ | sold 4%, released 4%, filmed 3% | **great 24%, good 15%**, excellent 10% |
| this is one of the ____ films i have ever seen | film 4%, two 3% | **best 43%, worst 11%** |
| the story is slow, ____ and far too long | *a comma* 4%, and 3% | funny 9%, **boring 7%** |
| the capital of france is ____ | unknown 8%, known 5% | not 2%, excellent 2% |

Each model is at home in its own world. The first one fills in 39% of the blanks in new Wikipedia articles, but only 28% in film reviews. For the second one it is the other way round: 26% and 38%. (Always guessing the most common piece gets less than 5%.)

Two answers show how far they still have to go. Neither knows the capital of France. And in "slow, ____ and far too long", the missing word should be a complaint, but the film model's first guess is *funny*. It knows what kind of word belongs there, but not yet whether it is praise.

## Does it help with a real task?

Now each model learns to judge film reviews from labelled examples. A third one starts from nothing, and plain word counting shows what is possible without any of this.

![Results](results/scores.png)

| Labelled examples | Word counting | BERT from nothing | BERT after Wikipedia | BERT after film reviews |
|---|---|---|---|---|
| 100 | 53.8% | 52.7% | 55.2% | **58.2%** |
| 1,000 | 68.0% | 65.6% | 64.4% | **70.3%** |
| 10,000 | **79.3%** | 76.4% | 76.8% | 78.0% |

*Average accuracy of three runs on 872 new sentences. Always guessing "positive" gets 50.9%. Word counting is the method from [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review).*

**Practice on the right text helps.** With 1,000 labelled examples, reading film reviews first adds 4.7 points. Its worst run (69%) beats the best run from nothing (68%).

**Practice on the wrong text does not.** After Wikipedia, the results are about the same as from nothing. The puzzles show why: this model expects acting to be *sold* or *released*. My first version read only Wikipedia, and pre-training made no difference. Asking why led to the comparison above.

**A complicated model needs that practice.** Without it, this transformer loses to plain word counting every time. With it, it wins as long as labels are few. With 10,000 labels, word counting is ahead again.

**With 100 examples, nothing is reliable.** Three runs of the same method differ by up to 11 points.

The full-size BERT read 3.3 billion words, over a thousand times as many as mine. In that much text there is something of everything, including films.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 51 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                       # needs no data
python download.py                     # 53 MB
python -m minibert.pretrain wiki       # about 14 minutes on a laptop GPU
python -m minibert.pretrain films      # the same
python -m minibert.finetune            # about 14 minutes
python -m minibert.baseline            # word counting, a few seconds
python -m minibert.plots
```

## Limits

- **It is small.** It has 4.8 million numbers and has read two million words. The full-size BERT has 110 million numbers. Trained on 64,000 labelled snippets, it gets 92.8% of the same sentences right, as I show in [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less).
- **The best round is chosen with 3,250 held-back labels.** Someone who has only 100 labels would not have those. This flatters all three BERT versions, but not the word counting, which has nothing to choose.
- **The three runs differ in their labelled examples, not in their pre-training.** Each text was used for pre-training only once.
- **The test sentences were used twice.** An earlier version, which read only Wikipedia, was scored on them too. I checked the changes after that on held-back training sentences.

## Credits

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018)
- Gururangan et al., *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks* (2020), who study the same question with full-size models
- The 3.3 billion words are from the BERT paper: 800 million from books and 2,500 million from Wikipedia
- Data: WikiText-2, Merity et al. (2016), CC BY-SA 3.0. SST-2, Socher et al. (2013). Unlabelled IMDB reviews, Maas et al. (2011)
- The transformer parts are explained step by step in [building-a-transformer-by-hand](https://github.com/bhargav0823aus-rgb/building-a-transformer-by-hand)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. **BERT in Miniature**: masked language model (you are here)
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
