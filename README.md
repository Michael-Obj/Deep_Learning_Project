# Robust SMS Spam Detection Under Unseen Text Alterations

Deep Learning project 

**Demo video:** [ADD LINK HERE]

## 1. Overview

SMS spam filters can be evaded with small text changes that a human still reads
easily, such as writing `fr33` for `free` or `pr-ize` for `prize`. This project asks:

> Does training a compact character-level CNN with controlled text augmentation make
> it more robust to alterations it never saw in training, and does it beat cheaper
> alternatives (character n-gram logistic regression, text normalization)?

The study uses the public UCI SMS Spam Collection, a task-appropriate set of
baselines, a character-level CNN with and without augmentation, and a frozen test
protocol. Held-out alteration types (word spacing) and a held-out severity (20% of
eligible positions) are never seen in training or validation.

**Short answer:** in the primary scenario (spam messages altered, ham unchanged),
augmentation produced no detectable benefit for the CNN, and a character n-gram
logistic regression matched or outperformed the CNN on most conditions. Details are
in Section 2 and in the report.

## 2. Main results

Test set: 777 messages (99 spam, 678 ham) in 746 near-duplicate groups. Spam is the
positive class. The table gives **spam F1** in the **spam-only** attack scenario
(primary). CNN rows show the mean ± SD over three training seeds.

| Model | Clean | Subst. 10% | Punct. 10% | Spacing 10% (unseen family) | Subst. 20% (unseen severity) | Punct. 20% (unseen severity) |
|---|---|---|---|---|---|---|
| majority (always ham) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| word_plain | 0.938 | 0.938 | 0.898 | 0.910 | 0.927 | 0.880 |
| word_aug | 0.938 | 0.932 | 0.909 | 0.915 | 0.926 | 0.891 |
| char_plain | 0.985 | 0.985 | 0.979 | 0.985 | 0.974 | 0.974 |
| char_aug | 0.974 | 0.969 | 0.974 | 0.969 | 0.963 | 0.963 |
| normalized_plain | 0.878 | 0.878 | 0.878 | 0.839 | 0.878 | 0.878 |
| cnn_plain | 0.966 ± 0.006 | 0.968 ± 0.003 | 0.963 ± 0.012 | 0.963 ± 0.012 | 0.970 ± 0.009 | 0.965 ± 0.005 |
| cnn_aug | 0.971 ± 0.006 | 0.971 ± 0.007 | 0.968 ± 0.007 | 0.966 ± 0.005 | 0.975 ± 0.005 | 0.966 ± 0.005 |

Paired group-bootstrap differences in absolute spam F1 (95% intervals):

- **Augmented vs. plain CNN, spam-only scenario:** +0.001 to +0.005 in every
  condition (clean: +0.005 [-0.006, 0.018]). All intervals include zero.
- **Augmented vs. plain CNN, all-message scenario** (ham also altered): substitution
  10% +0.023 [0.008, 0.043] and substitution 20% +0.047 [0.024, 0.075]. The other
  conditions' intervals include zero.
- **Augmented CNN vs. best baseline** (`char_plain`, chosen on validation only):
  clean -0.013 [-0.028, -0.003]; spacing 10% -0.019 [-0.037, -0.006];
  substitution 20% +0.001 [-0.018, 0.019].

Caveats: only 99 test spam messages, so differences of a point or two are within
sampling noise; intervals condition on the fixed split and seeds and are not
corrected for multiple comparisons; the one-point clean-F1 target in the proposal is
descriptive, not a powered noninferiority test. The full tables, per-seed results,
figures and error analysis are in `results/` and the report.

## 3. Repository structure

```text
sms_robustness/             Python package (run as: python -m sms_robustness <command>)
  __main__.py               Command-line interface
  data.py                   Download, audit, deduplicate, group, split, review sheet
  alterations.py            Alteration rules, augmentation, normalization defense
  models.py                 Character CNN and logistic-regression wrappers
  training.py               Searches, early stopping, thresholds, seeds
  metrics.py                Spam F1, precision, recall, AP, AUROC, ham FPR, bootstrap
  evaluation.py             Freeze, final evaluation, audits
  diagnostics.py            Post-freeze nearest-training similarity diagnostic
  plots.py                  Figures
  common.py                 Seeds, hashing, run records
configs/
  main.yaml                 Full study configuration
  development.yaml          Fast code check (not a result)
tests/test_protocol.py      Automated tests
scripts/
  review_cli.py             Helper for recording the human review
  estimate_runtime.py       CPU time extrapolation
docs/
  EXPERIMENT_PROTOCOL.md    Implementation decisions for the accepted proposal
  DEMO_GUIDE.md             Notes for the demonstration
review_materials/           Completed 100-example human review (small, training-only)
results/                    Aggregate tables, figures and freeze record of the main run
requirements.txt, pyproject.toml, .github/workflows/tests.yml
```

`data/` and `runs/` are git-ignored: the dataset, model checkpoints and
message-level predictions are not in the repository.

## 4. Installation

Use **Python 3.11 or 3.12** (the reported run used 3.12.10). A CPU is sufficient.
Run commands from the repository root.

```bash
python -m venv .venv
# macOS/Linux:        source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

The unit tests should all pass before you start. If the PyTorch CPU index cannot
find `torch==2.5.1`, your Python version is probably newer than 3.12; use 3.12.

## 5. Reproducing the main experiment

The data are downloaded automatically from UCI and checked against a SHA-256.

```bash
# 1. Data: download, audit, deduplicate, group near-duplicates, split 70/15/15
python -m sms_robustness prepare
python -m sms_robustness review-sheet

# 2. Human review of 100 training-only altered examples (see Section 6)
python scripts/review_cli.py --reviewer "Your Name"

# 3. Train all models (validation-only searches, 12 configurations per trainable variant)
python -m sms_robustness train-baselines
python -m sms_robustness train-cnn

# 4. Freeze models, thresholds and the strongest baseline (validation only)
python -m sms_robustness freeze

# 5. Final evaluation on the test set (runs once; refuses to run twice)
python -m sms_robustness evaluate

# 6. Figures
python -m sms_robustness plot
```

Notes:

- Defaults are `--data-dir data --run-dir runs/main --config configs/main.yaml`.
- `train-cnn` can be interrupted and resumed with the same command; finished
  candidates are kept.
- The run refuses changed source code, data or configuration under the same run
  name. Use a new `--run-dir` after any change made before final testing.
- `freeze` checks the completed searches and the 100-row review; `evaluate`
  verifies the freeze before it loads any test message.
- Offline machines: download the archive elsewhere and use
  `python -m sms_robustness prepare --archive /path/to/sms+spam+collection.zip`.
  Expected SHA-256:
  `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`.
- CPU is the verified default. For CUDA, install a compatible PyTorch wheel, set
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python, and pass
  `--device cuda`. Exact cross-platform numerical agreement is not guaranteed.
- To estimate remaining CPU time after the first CNN candidate finishes:
  `python scripts/estimate_runtime.py runs/main/search/cnn_plain/config00/metadata.json --remaining-fits 27 --max-epochs 25`

## 6. Human review of the alterations

Before freezing, the reviewer reads 100 generated training-only examples (original
vs. altered message) and records, for each, whether a person would still give the
**same label** (`label_preserved`) and whether the altered message is **still
readable** (`readable`). `freeze` requires `yes` on every row and checks that each
row matches the implemented alteration generator. If a row fails, the alteration
rules must be revised before full training, and any code change requires a new run
directory.

**Review outcome.** All 100 examples were judged by the reviewer (Michael Oluwole).
In the first pass, 15 rows (IDs 8, 9, 10, 11, 14, 15, 16, 18, 19, 20, 21, 27, 28,
47, 49) were marked "no". [DESCRIBE EXACTLY WHAT YOU DID NEXT, e.g. "I re-read
these rows against a clearer wording of the question and concluded that the
alterations preserved the label and readability."] The final committed sheet,
`review_materials/alteration_review.csv`, records `yes` for both questions on all
100 rows. [CONFIRM: No code or configuration change was made as a result of the
review.]

## 7. Demonstration

After training:

```bash
# Three fixed illustrative messages
python -m sms_robustness demo --artifact runs/main/models/cnn_aug_seed17 --examples

# One message
python -m sms_robustness predict --artifact runs/main/models/cnn_aug_seed17 --text "Claim your free reward today"

# Interactive prompt (empty line exits)
python -m sms_robustness demo --artifact runs/main/models/cnn_aug_seed17
```

The output gives the spam score, the frozen decision threshold and the label. The
score is not a calibrated real-world risk, and these demonstrations are
illustrations, not evaluation: they include mistakes, and the quantitative
evidence is in Section 2. Only load checkpoint files you trained or trust.

## 8. Method summary

### Data

UCI SMS Spam Collection (Almeida and Hidalgo, CC BY 4.0): 5,574 labeled messages
(4,827 ham, 747 spam). 403 exact duplicates are removed (5,171 unique messages, no
conflicting labels). Near-duplicate templates are grouped before splitting
(normalized templates plus character 3 to 5-gram cosine similarity >= 0.92 and length
ratio >= 0.8; 5,002 groups, largest 12) and every group stays in one split.

| Split | Messages | Spam | Groups |
|---|---|---|---|
| Train | 3,620 | 458 | 3,506 |
| Validation | 774 | 96 | 750 |
| Test | 777 | 99 | 746 |

Splitting uses `StratifiedGroupKFold` (20 folds, seed 2026): folds 0 to 2 are test,
3 to 5 validation, 6 to 19 training. Vocabularies, TF-IDF weights, class weights and
length limits are fitted on training data only. Altered copies are generated after
splitting and keep their parent's group.

### Models

| Variant | Description | Augmentation |
|---|---|---|
| majority | Always predicts ham | None |
| word_plain / word_aug | Word TF-IDF + logistic regression | Without / with |
| char_plain / char_aug | Character n-gram TF-IDF + logistic regression | Without / with |
| normalized_plain | Fixed normalization + word TF-IDF + logistic regression | None |
| cnn_plain / cnn_aug | Character embeddings + parallel CNN + global max pooling | Without / with |

**CNN.** Training-only character vocabulary (padding and unknown symbols), case and
punctuation retained, 32-dimensional embeddings, parallel 1D convolutions of widths
3, 5 and 7, ReLU, padding-aware global max pooling, dropout, one output logit.
Weighted binary cross-entropy (training class ratio), Adam, batch size 64, gradient
clipping at 5, at most 25 epochs, early-stopping patience 4. The search covers
learning rate {0.001, 0.003}, dropout {0.2, 0.4} and filters {32, 64, 96}. Selected
settings (seed 17): `cnn_plain` 64 filters, dropout 0.2, lr 0.003 (34,561
parameters); `cnn_aug` 96 filters, dropout 0.2, lr 0.003 (50,113 parameters).
Configurations are selected on seed 17, then retrained with seeds 29 and 43. Seed 17
is therefore both the selection seed and part of the reported mean.

**Logistic regression.** Each variant gets 12 configurations (C in {0.25, 1, 4}, two
n-gram ranges, class weight none or balanced), tuned on validation only, with the
same budget as the CNN.

**Model selection (all models).** One shared validation objective: mean spam F1 over
clean validation, spam-only 10% substitution and spam-only 10% punctuation
insertion. The decision threshold is searched on 0.01 to 0.99 and frozen before
testing. The strongest baseline is chosen on validation only.

### Alterations

Eligible tokens are ASCII alphabetic words of at least 4 letters; URLs and emails
are masked first, and numbers and mixed identifiers are never selected.

- **Substitution:** a/e/i/o/s/t become 4/3/1/0/5/7.
- **Punctuation:** inserts `.`, `-` or `*` between two letters inside a word.
- **Spacing** (held out): inserts one space inside a word.
- **Severity:** edits = ceil(rate x eligible sites), so short messages can have a
  higher effective severity than the nominal rate. Realized edit counts and
  unchanged messages are exported rather than hidden.

Training augmentation keeps every original message and adds one altered copy per
message (both classes) using substitution or punctuation at 5% or 10%.

| Test condition | Family | Severity | Seen in training or validation? |
|---|---|---|---|
| Clean | none | 0 | clean |
| Familiar | substitution, punctuation | 10% | yes |
| Unseen family | spacing | 10% | no |
| Unseen severity | substitution, punctuation | 20% | no |

Each altered condition runs in a **spam-only** (primary) and an **all-message**
(secondary) scenario.

### Normalization defense

Lowercases, removes `.`, `-` and `*` only between two letters, and maps leetspeak
digits back to letters only inside letter-starting mixed tokens (at least two letters,
at most 50% digits). Prices, phone numbers and tokens such as `5pm` or `1st` are
preserved. It does not undo inserted spaces.

### Evaluation

Primary metric: spam F1. Also reported: spam precision, recall, average precision,
AUROC, accuracy and ham false-positive rate. Absolute altered F1 is always shown
next to the clean-to-altered drop. CNN results average per-seed metrics (not an
ensemble). Uncertainty comes from paired bootstrap resampling of near-duplicate
groups (2,000 repetitions, seed 411), shared across methods; altered copies are not
counted as independent observations. Final test results were not used for tuning.

### Leakage precautions

- Exact duplicates are removed before splitting; near-duplicate groups stay together.
- Predictive features and class weights use training data only.
- Augmentation happens after splitting; spacing and 20% severity never appear in
  training or validation.
- Model selection, thresholds and baseline choice use validation only.
- After freezing, a nearest-training similarity diagnostic is computed for the test
  set (`results/cross_split_similarity_summary.json`). It is descriptive and is not
  a leakage certificate.

## 9. Output files

Under the run directory (`runs/main/`, not committed):

| Path | Contents |
|---|---|
| `run.json` | Environment, protocol, code and split fingerprints |
| `models/*/metadata.json` | Selected settings, threshold, timing, seed |
| `models/cnn*/history.csv` | Training loss and validation objective per epoch |
| `freeze.json` | Frozen protocol and validation-best baseline |
| `evaluation/metrics_per_seed.csv` | Absolute metrics, confusion counts, clean F1, F1 drop |
| `evaluation/metrics_summary.csv` | Variant means and seed standard deviations |
| `evaluation/paired_comparisons.csv` | Paired bootstrap differences and 95% intervals |
| `evaluation/alteration_audit.csv` | Realized edit counts and effective severities |
| `evaluation/cross_split_similarity*` | Nearest-training similarity diagnostic |
| `evaluation/predictions.csv` | Message-level scores and decisions |
| `evaluation/errors.csv` | Misclassified original/altered messages |
| `figures/` | Training curves, robustness plots, confusion matrices |

`results/` in this repository contains the small aggregate files: `metrics_summary.csv`,
`paired_comparisons.csv`, `cross_split_similarity_summary.json`, `freeze.json` and
the figures.

## 10. Provenance of the reported run

- Python 3.12.10, PyTorch 2.5.1 (CPU), scikit-learn 1.8.0, Windows 11, 2 threads.
- Configuration: `configs/main.yaml` (SHA-256 `072f6626ae387724970d2d992c527a4b092b2418bfd205b53b230892c183f1db`).
- The run was executed before the first git commit, so `run.json` records
  `git_commit: null`. The exact code state is identified by the source hash
  `13fd8ef9a033a4ec1fc323bea3d83c6f4da1ff72538b013986457ce6f6b14001`, also in
  `results/freeze.json`.
- Seeds: split 2026; CNN training 17, 29, 43; alterations 2718; augmentation 31415;
  bootstrap 411.
- Approximate time for `train-cnn`: [ADD YOUR OBSERVED TIME].

## 11. Limitations

- Small, older, UK-centred corpus. The test set has only 99 spam messages, so small
  differences are within sampling noise.
- Alterations are fixed random disturbances, not adaptive attacks, and only three
  families are tested. The character-level models changed little under them, so
  these tests were fairly mild.
- Results do not show effectiveness against current phishing campaigns, other
  languages or an attacker who adapts to the model.
- The normalization baseline is designed around the known substitution table, so
  it is not a defense against unknown alterations.
- Seed 17 was used for configuration selection and is also in the CNN mean.
- The run predates the first git commit (see Section 10).


## References

1. T. Almeida and J. Hidalgo. SMS Spam Collection. UCI Machine Learning Repository,
   2011. [doi:10.24432/C5CC84](https://doi.org/10.24432/C5CC84).
2. X. Zhang, J. Zhao, and Y. LeCun. Character-level Convolutional Networks for Text
   Classification. NeurIPS 28, 2015. [arXiv:1509.01626](https://arxiv.org/abs/1509.01626).
