# Code map: Mini BERT From Scratch

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [model.py](../src/minibert/model.py) | The model: a small BERT. | nothing else here |
| [tokenizer.py](../src/minibert/tokenizer.py) | Splits text into word pieces with byte-pair encoding. | nothing else here |
| [text.py](../src/minibert/text.py) | Prepares the texts and hides words. | [model.py](#modelpy), [tokenizer.py](#tokenizerpy) |
| [pretrain.py](../src/minibert/pretrain.py) | Step 1: learn language by filling in blanks. | [model.py](#modelpy), [text.py](#textpy) |
| [finetune.py](../src/minibert/finetune.py) | Step 2: learn to judge film reviews. | [groups.py](#groupspy), [model.py](#modelpy), [text.py](#textpy) |
| [groups.py](../src/minibert/groups.py) | Works out which training snippets were cut from the same sentence. | nothing else here |
| [baseline.py](../src/minibert/baseline.py) | A reality check: plain word counting with the same labelled examples. | [finetune.py](#finetunepy), [text.py](#textpy) |
| [plots.py](../src/minibert/plots.py) | Draws the pictures. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## model.py

The model: a small BERT.

`forward` turns a text into a list of numbers for every position. Two small additions use it: `fill_in` scores all word pieces for a blank, and `classify` gives one answer for the whole text. So the same body serves both steps of the project.

The table of words is used twice, at the beginning to look words up, and at the end to turn numbers back into words. That saves 1.5 million numbers.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Table`](../src/minibert/model.py#L14) | Multiplies by a table of learned numbers and adds a shift | The basic building block | `Block.__init__`, `MiniBERT.__init__` |
| [`.__init__()`](../src/minibert/model.py#L15) | Fills it with small random numbers<br>*Takes* `n_in`, `n_out` | Learning needs a starting point | runs when you create one |
| [`.forward()`](../src/minibert/model.py#L19) | Multiplies the input by the table and adds the shift<br>*Takes* `x` | Attention, the feed-forward part and both outputs are all built from this one step | runs when you call the object, as in `x(...)` |
| [`class Norm`](../src/minibert/model.py#L23) | Gives each word's numbers an average of 0 and a spread of 1 | Keeps a deep network steady | `Block.__init__`, `MiniBERT.__init__` |
| [`.__init__()`](../src/minibert/model.py#L26) | Creates a learnable scale and shift<br>*Takes* `size` | The model can undo the effect where that helps | runs when you create one |
| [`.forward()`](../src/minibert/model.py#L30) | Centres each word's numbers, evens out their spread, then rescales them<br>*Takes* `x` | Runs before attention and before the feed-forward part, so neither sees extreme numbers | runs when you call the object, as in `x(...)` |
| [`class Block`](../src/minibert/model.py#L35) | Attention, then a feed-forward part, each with a shortcut | The unit that is stacked to build the model | `MiniBERT.__init__` |
| [`.__init__()`](../src/minibert/model.py#L38) | Creates four tables for attention and two for the feed-forward part<br>*Takes* `size`, `heads`, `drop` | Attention gathers information, and the other two think about it | runs when you create one |
| [`.attention()`](../src/minibert/model.py#L44) | Lets every word gather information from all the others<br>*Takes* `x`, `real` | Unlike a GPT, it may look in both directions | `.forward()` |
| [`.forward()`](../src/minibert/model.py#L51) | Adds what attention found, then what the feed-forward part made of it<br>*Takes* `x`, `real` | Adding, and not replacing, lets the signal pass through many layers | runs when you call the object, as in `x(...)` |
| [`class MiniBERT`](../src/minibert/model.py#L56) | The whole model, with one output for blanks and one for a task | The same body serves both steps | `main` in pretrain.py, `teach` in finetune.py |
| [`.__init__()`](../src/minibert/model.py#L57) | Creates the word table, the position table and the blocks<br>*Takes* `vocab`, `size=256`, `layers=4`, `heads=4`, `longest=128`, `drop=0.1`, `classes=2` | The settings are saved with the model | runs when you create one |
| [`.forward()`](../src/minibert/model.py#L68) | Reads a text and returns a list of numbers for every position<br>*Takes* `ids` | Everything else is built on this | runs when you call the object, as in `x(...)` |
| [`.fill_in()`](../src/minibert/model.py#L74) | Scores every word piece for a blank<br>*Takes* `hidden` | Used for pre-training | `blank_loss` in pretrain.py, `solve` in pretrain.py |
| [`.classify()`](../src/minibert/model.py#L78) | Averages the numbers of all words and decides from that<br>*Takes* `ids` | Used for judging the reviews, and only this last small part is new | `right` in finetune.py, `teach` in finetune.py |

## tokenizer.py

Splits text into word pieces with byte-pair encoding.

It works on bytes and not on letters. Every text consists of the same 256 byte values, so no character can ever be unknown, not even an emoji. The first 256 numbers stand for the bytes, and each merge adds one more.

Spaces belong to the word that follows them. That is why the pieces can be joined again without guessing where the spaces were.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/minibert/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `Pieces.load` in text.py |
| [`.__init__()`](../src/minibert/tokenizer.py#L11) | Builds the vocabulary from a list of merges<br>*Takes* `merges=()` | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/minibert/tokenizer.py#L19) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/minibert/tokenizer.py#L23) | Joins the most common pair again and again<br>*Takes* `text`, `vocab_size` | Learns useful pieces from the training text | `Pieces.load` in text.py |
| [`._encode_piece()`](../src/minibert/tokenizer.py#L52) | Splits one word and remembers the result<br>*Takes* `piece` | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/minibert/tokenizer.py#L63) | Turns text into piece numbers<br>*Takes* `text` | The way into the model | `Pieces.number` in text.py |
| [`.decode()`](../src/minibert/tokenizer.py#L66) | Turns piece numbers back into readable text<br>*Takes* `ids` | The model answers in numbers, and people need words | `Pieces.word` in text.py |
| [`.save()`](../src/minibert/tokenizer.py#L69) | Writes the merges to a file<br>*Takes* `path` | So that training is only needed once | `Pieces.load` in text.py |
| [`.load()`](../src/minibert/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer<br>*Takes* `path` | Gives exactly the same splits every time, with no new training | `Pieces.load` in text.py |
| [`_merge()`](../src/minibert/tokenizer.py#L79) | Joins one pair wherever it appears<br>*Takes* `ids`, `pair`, `new_id` | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## text.py

Prepares the texts and hides words.

`Pieces` wraps the tokenizer and moves all its numbers up by three, to make room for the filler, the front mark and the blank. `hide` prepares the puzzles, and draws new blanks each time, so that no text ever looks the same twice.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`wiki()`](../src/minibert/text.py#L15) | Reads Wikipedia text in lower case<br>*Takes* `split` | For pre-training: no labels needed | `Pieces.load`, `TEXTS` in pretrain.py, `main` in pretrain.py |
| [`spaced()`](../src/minibert/text.py#L20) | Gives reviews from the web the same style as the labelled ones<br>*Takes* `text` | "It's" and "it 's" must become the same pieces, or the model would not recognise them | `films` |
| [`films()`](../src/minibert/text.py#L26) | Reads film reviews that nobody has labelled<br>*Takes* `split` | The other text to learn from: about the right subject, but with no answers in it | `TEXTS` in pretrain.py |
| [`reviews()`](../src/minibert/text.py#L33) | Reads the film reviews and their labels<br>*Takes* `split` | These are the labelled examples for step 2 | `Pieces.load`, `main` in baseline.py, `main` in finetune.py |
| [`class Pieces`](../src/minibert/text.py#L38) | Word pieces, with extra numbers for filler, front and blank | The model needs these three special marks | `main` in finetune.py, `main` in pretrain.py |
| [`.__init__()`](../src/minibert/text.py#L41) | Stores a tokenizer and leaves room for the three special numbers<br>*Takes* `tokenizer` | Every ordinary piece number is moved up by three | runs when you create one |
| [`.__len__()`](../src/minibert/text.py#L44) | Says how many pieces there are | The model needs to know this | runs for `len(x)` |
| [`.number()`](../src/minibert/text.py#L47) | Turns text into numbers, with [blank] as a blank<br>*Takes* `text` | Used for training text and for puzzles | `main` in finetune.py, `solve` in pretrain.py, `strips` |
| [`.word()`](../src/minibert/text.py#L54) | Turns one number back into text<br>*Takes* `i` | Used to show the guesses | `solve` in pretrain.py |
| [`.load()`](../src/minibert/text.py#L58) | Loads the tokenizer, or trains it the first time<br>*Takes* `size=6000`, `path` | Training takes a minute, so it is done once | `main` in finetune.py, `main` in pretrain.py |
| [`pad()`](../src/minibert/text.py#L66) | Adds the front mark and fills texts up to the same length<br>*Takes* `rows`, `longest=128` | A table needs rows of equal length | `right` in finetune.py, `solve` in pretrain.py, `teach` in finetune.py |
| [`hide()`](../src/minibert/text.py#L72) | Chooses 15% of the pieces to guess and hides most of them<br>*Takes* `ids`, `vocab`, `rng`, `share=0.15` | This is the puzzle that BERT learns from | `check` in pretrain.py, `main` in pretrain.py |
| [`strips()`](../src/minibert/text.py#L85) | Cuts a long text into rows of equal length<br>*Takes* `text`, `pieces`, `length=127` | Every row is full, so no training time is wasted on filler | `examine` in pretrain.py, `main` in pretrain.py |

## pretrain.py

Step 1: learn language by filling in blanks.

Both models read exactly the same number of pieces, and start from the same random numbers. So any difference between them comes from the text.

At the end, `examine` tests a model on both kinds of text and asks it eight puzzles. The answers are saved, and the tables in the README are made from them.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`blank_loss()`](../src/minibert/pretrain.py#L18) | Measures how surprised the model is by the hidden words<br>*Takes* `model`, `x`, `answers` | This is what training reduces | `check`, `main` |
| [`check()`](../src/minibert/pretrain.py#L26) | Measures it on held-back text<br>*Takes* `model`, `data`, `vocab`, `device` | Shows whether the model still improves | `examine`, `main` |
| [`solve()`](../src/minibert/pretrain.py#L37) | Lists the best guesses for a blank<br>*Takes* `model`, `pieces`, `text`, `top=5` | Shows what the model has learned, better than any score does | `examine` |
| [`examine()`](../src/minibert/pretrain.py#L45) | Tests a model on both kinds of text and asks it eight puzzles<br>*Takes* `model`, `pieces`, `device` | Shows that a model knows what it has read, and little else | `main` |
| [`main()`](../src/minibert/pretrain.py#L51) | Trains one model, on Wikipedia or on film reviews, and saves it | Run it once for each. Both read exactly the same amount | you, from the command line |

## finetune.py

Step 2: learn to judge film reviews.

`main` runs 27 trainings: three starting points, three numbers of examples and three random draws. All of them are checked on the same held-back sentences and tested on the same 872 others.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`right()`](../src/minibert/finetune.py#L15) | Says which reviews were judged correctly<br>*Takes* `model`, `rows`, `y`, `device` | Used for checking and for the final test | `main`, `teach` |
| [`teach()`](../src/minibert/finetune.py#L25) | Trains on some labelled reviews and keeps the best round<br>*Takes* `pretrained`, `rows`, `y`, `check`, `check_y`, `seed`, `device`, `settings` and 3 more | Works in the same way from every starting point | `main` |
| [`split()`](../src/minibert/finetune.py#L53) | Keeps some whole sentences aside, with all their snippets<br>*Takes* `texts`, `aside=350` | A snippet of a training sentence would make the check far too easy | `main`, `main` in baseline.py |
| [`main()`](../src/minibert/finetune.py#L60) | Compares three starting points with 100, 1,000 and 10,000 labelled examples | Produces the second chart in the README | you, from the command line |

## groups.py

Works out which training snippets were cut from the same sentence.

The snippets are sorted from long to short. Each one is compared with the longer ones: if it is found inside one of them, it joins that group, and otherwise it starts a new group. To avoid comparing everything with everything, it only looks at groups that contain the rarest word of the snippet.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`group_by_sentence()`](../src/minibert/groups.py#L10) | Gives every snippet a group number, shared by all snippets of one sentence<br>*Takes* `texts` | Pieces of one sentence must not land in both training and checking, or the check is far too easy | `split` in finetune.py |

## baseline.py

A reality check: plain word counting with the same labelled examples.

It uses exactly the same labelled examples as BERT, drawn with the same random numbers. So the two can be compared line by line.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/minibert/baseline.py#L16) | Trains logistic regression on words and pairs of words, and tests it | If BERT cannot beat this, all the extra work was for nothing | you, from the command line |

## plots.py

Draws the pictures.

It reads the four files in `results/`, so all the steps before it have to be finished.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/minibert/plots.py#L19) | Draws the guesses of both models, what they know, and the comparison | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L17) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_minibert.py](../tests/test_minibert.py)**

- Attention matches pytorch
- Norm matches pytorch
- It reads in both directions
- Filler changes nothing
- Hiding
- Learns to fill in blanks
- Web reviews get the same style as the labelled ones
- Snippets of one sentence stay together
- Pieces
