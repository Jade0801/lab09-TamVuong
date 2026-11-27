# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/Jade0801/lakeshore-ticket-sorter
Space: none, fallback used because my Hugging Face account is newer than 30 days and could not create a free ZeroGPU Space.

## What it does

Lakeshore Bike Share sorts short support messages by hand into four queues: billing,
bike_fault, station and account. This project asks whether fine-tuning a pretrained
model (DistilBERT) helps to suggest the right queue, compared with two cheap baselines
(always predicting the most common label, and TF-IDF with logistic regression), when
only a few hundred labelled messages exist. The fine-tuned model is published on the
Hugging Face Hub, and a small Gradio app runs locally.

All messages are invented (`tickets_data.py`, given and unchanged).

## How to run it

```bash
# 1. environment (Python 3.12, conda-forge)
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish

# 2. the whole experiment: writes reports/ and the model/ folder
#    (model/ is about 250 MB and is not committed; this command recreates it)
python run_experiments.py

# optional quick smoke test (tiny sizes, writes to reports_quick/ and model_quick/)
python run_experiments.py --quick

# 3. the app, locally
python app.py

# 4. checks
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The first run downloads `distilbert/distilbert-base-uncased`, so it needs an internet
connection. The comparison grid is 36 runs (4 methods x 3 sizes x 3 seeds) and the fine-tuning
runs in it took about 45 minutes on my laptop CPU (the tuning runs take extra time).

## Data and split

`make_tickets()` is called with its default arguments and gives 1,200 invented
messages: 347 bike_fault, 331 station, 277 billing and 245 account. About one message
in eight says nothing about its topic (for example "This happened again today."), so
its label cannot be known from the text, and about one in ten mixes two topics (the
label is the first one). Because of this no model can reach 100%, and a score near 100%
would be a warning sign.

The data is split once (`prepare.py`), before anything is fitted: a stratified
60/20/20 split with seed 42 gives 720 training, 240 validation and 240 test rows that
do not overlap. Small training samples of 50, 150 and 400 rows are drawn from the
training rows only, stratified by label, using the run's seed (0, 1 or 2). Every
method in a run sees exactly the same sampled rows.

## Methods

- **Most common label:** always predicts the most frequent label in the training
  sample.
- **TF-IDF + logistic regression:** TF-IDF on words and word pairs, then logistic
  regression (C = 10, not tuned). Fitted on the same sampled rows as the model.
- **DistilBERT, fine-tuned** (`distilbert/distilbert-base-uncased`, my own training
  loop, AdamW, batch size 16, maximum length 64, each batch padded to its longest
  message by a data collator). Two ways of using it:
  - *head only:* the body is frozen and only the new classification head is trained;
  - *whole model:* every weight is trained.
- **Seeds:** 0, 1 and 2 seed the sampling, the new head and the shuffling of batches.
- **How the settings were chosen:** on the **validation** rows only, never the test
  rows. I tried three learning rates for each variant, with up to 6 epochs, on a
  150-row sample (seed 0) and kept the learning rate and the epoch count with the best
  validation accuracy (`reports/tuning.csv`, `reports/settings.json`):

| Variant | Learning rates tried | Best validation accuracy at each | Chosen |
|---|---|---|---|
| Head only | 1e-3, 3e-3, 1e-2 | 0.779, 0.771, 0.754 | 1e-3, 6 epochs |
| Whole model | 2e-5, 5e-5, 1e-4 | 0.896, 0.912, 0.908 | 5e-5, 5 epochs |

The training loss and validation accuracy of every epoch of every run are in
`reports/training_log.csv`, and every run is in `reports/results.csv`.

## Results

Validation accuracy, mean (range over 3 seeds), scored on the same 240 validation rows
by every method (`reports/summary.csv`):

| Method | 50 examples | 150 examples | 400 examples |
|---|---|---|---|
| Most common label | 0.279 (0.275 to 0.288) | 0.288 (0.288 to 0.288) | 0.288 (0.288 to 0.288) |
| TF-IDF + logistic regression | 0.650 (0.646 to 0.658) | 0.808 (0.792 to 0.817) | 0.840 (0.817 to 0.854) |
| DistilBERT, head only | 0.658 (0.604 to 0.688) | 0.774 (0.750 to 0.792) | 0.835 (0.812 to 0.863) |
| DistilBERT, whole model | 0.758 (0.725 to 0.808) | 0.886 (0.867 to 0.913) | 0.906 (0.896 to 0.921) |

![Learning curve](reports/learning_curve.png)

- **Whole-model fine-tuning beat TF-IDF at every size**, and its range over seeds does
  not overlap with the TF-IDF range at 50, 150 or 400 examples.
- **Head-only fine-tuning did not clearly beat TF-IDF.** The ranges overlap at 50 and
  400 examples, and at 150 TF-IDF was slightly ahead on average.
- Whole-model gains are largest with few examples (about 11 points at 50, 8 at 150 and
  7 at 400 over TF-IDF).

**Final check.** I chose the final method on the validation rows (whole-model
fine-tuning, best mean at 400 examples). Then, once, I scored the 240 test rows with
the seed-0 model of each method trained on 400 examples (`reports/final.json`):

| Method | Test accuracy | Test macro F1 |
|---|---|---|
| Most common label | 0.292 | 0.113 |
| TF-IDF + logistic regression | 0.871 | 0.869 |
| DistilBERT, head only | 0.812 | 0.815 |
| DistilBERT, whole model | 0.904 | 0.903 |

The confusion matrix of the whole-model run is in `reports/confusion_matrix.png`. Its
most common mistake is a station message sent to billing (7 of 66 station messages).
The test scores agree with the validation scores. The full explanation for the support
lead is in `REPORT.md`.

## Your own 40 messages

`data/own_messages.csv` holds 40 messages, ten for each queue, with short messages,
long messages and spelling slips. They were never used for training or for choosing
settings, and each model scored them once at the end:

| Method | Accuracy on the 40 messages | Accuracy on the test rows |
|---|---|---|
| Most common label | 0.250 | 0.292 |
| TF-IDF + logistic regression | 0.850 | 0.871 |
| DistilBERT, head only | 0.825 | 0.812 |
| DistilBERT, whole model | 0.875 | 0.904 |

The result is similar to the test result, and the ordering of the methods is almost
the same (the whole model is best, then TF-IDF and head only close together). The
whole model scored 3 points lower on my own messages than on the test rows, but with
only 40 messages one message is worth 2.5 points, so this is a small difference and
I cannot say the generated data flatters the models by much.

## Publishing

```bash
hf auth login                      # on my own computer; no token is stored in any file
python publish.py --username Jade0801
```

publish.py uploads model/ (with its model card) to a public model repository on the
Hugging Face Hub (https://huggingface.co/Jade0801/lakeshore-ticket-sorter). The model
weights are not committed to GitHub (model/ is in .gitignore); python run_experiments.py
recreates them.

Space: none, fallback used because my Hugging Face account is newer than 30 days and could
not create a free ZeroGPU Space. To run the app from the published Hub model instead of a
local folder, set MODEL="Jade0801/lakeshore-ticket-sorter" and run python app.py.
Demo video: https://drive.google.com/file/d/1qdn8f51Oo236_BYDwplZSGc9HPnD72Ca/view?usp=sharing
## Tests

`python -m pytest` runs 15 test functions (17 test cases) in `tests/`: the split sizes
and no-overlap check (parametrized over three seeds), the small-sample function,
TF-IDF against the most common label, tokenization and truncation, freezing the body,
head-only training leaving the body unchanged, full fine-tuning changing the body, the
same seed repeating a run, memorizing a tiny batch, saving and reloading a model, the
model card headings, and the app (a score for every queue that sum to one, and a clear
message for empty text). The model tests use tiny samples and download DistilBERT the
first time.

## Limitations

- **The text is invented.** The messages repeat a small set of sentence patterns, so
  these scores are probably higher than they would be on real customer messages.
- **Only three seeds and one split.** The ranges show the noise, but three seeds is a
  small number, and the test set has only 240 rows (one row is 0.4 points).
- **Settings were tuned on one setup.** The learning rate and epochs were chosen with
  one sample size (150) and one seed, from three learning rates and at most 6 epochs.
  Head-only training was still improving at epoch 6, so it might do better with more
  epochs, and that would change how it compares with TF-IDF.
- **The baseline was not tuned.** TF-IDF used a fixed C = 10, so it received less
  tuning than the fine-tuned models.
- **The validation rows are used twice:** to choose the settings and the final method,
  and to draw the learning curve, so the validation scores are slightly optimistic.
  The test rows were scored once.
- **Only one pretrained model (DistilBERT) and my own small set of 40 messages** were
  tried, so I cannot say if other models would behave the same way.
