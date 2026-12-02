# Implementation decisions for the accepted proposal

## Fixed protocol

The accepted PDF is the scientific specification. This file spells out choices
left open in that proposal. The main config is the full study; development config
is only a code check. No final-test outcome should determine these choices.

## Duplicate grouping and splitting

1. Parse the official UTF-8 tab-separated file, retaining original text and labels.
   Report malformed/empty rows. Do not strip valid message text or silently relabel.
2. Exclude **all** original rows for any exact text assigned conflicting labels.
3. Keep one copy per remaining exact text and sort deterministically by SHA-256 ID.
4. Make unsupervised grouping templates: lowercase; replace URL-like substrings
   with `urltoken`; digit runs with `numbertoken`; other nonletters with spaces;
   collapse spaces. Join identical templates. Then join pairs of templates of
   length >=20 with character 3--5 TF-IDF cosine >=.92 and length ratio >=.8.
   Connected components define groups. Transitivity can create larger groups.
5. Use StratifiedGroupKFold with 20 folds, shuffle=True, seed2026. Folds0--2 become
   test,3--5 validation,6--19 training. Do not try alternative seeds based on scores.
6. Save the actual counts, largest group and parent-ID/group/split manifest.

Template grouping sees all unlabeled text solely to prevent copies crossing
partitions; its TF-IDF is **not** reused by any predictive model. This grouping
rule is heuristic. It cannot prove that every semantic or campaign duplicate was
detected. Source/geographic bias and the old corpus remain limitations. The split
is neither chronological nor a deployment distribution guarantee.

## Selection, randomness and hypotheses

The validation objective and thresholds are identical across methods. The first
CNN seed selects hyperparameters, after which the other two seeds reuse those
hyperparameters. Separate augmented/plain searches allow each condition its own
best validation settings. This means the ablation estimates the effect of the
augmentation training strategy **with retuning**, rather than changing only one
fixed hyperparameter configuration. If a strictly fixed-architecture ablation is
later added, label it as an additional experiment.

Seed17 also appears in the three-seed summary, so its validation score is favored
by the configuration search. The test set is not involved in that selection.
Disclose this in the report rather than treating all three validation scores as
equally independent of selection.

All seeds are integers in the config. Alteration seeds use SHA-256 of immutable
parent ID + family + severity + global seed; never Python's process-randomized
`hash()`. Do not independently alter spam in the two scenarios. Training adds one
fixed altered copy per original, rather than resampling each epoch. Altered
validation copies are generated from validation originals using training-permitted
recipes. No held-out spacing or 20% examples influence selection or manual review.

Hypothesis 1: augmentation reduces the CNN's F1 degradation on held-out conditions.
Hypothesis 2 sets a descriptive target: the clean F1 cost is at most .01 (one
percentage point). With approximately 99 test spam messages, do not claim the
study statistically confirms or rejects that small noninferiority margin. Show
the observed difference and bootstrap interval; failure to reject a difference
is not proof of equivalence. Absolute altered F1 and ham FPR must
accompany the drop analysis. The strongest baseline is fixed by validation only.
Examine held-out spacing and severity conditions separately rather than silently
pooling them into one favorable endpoint.

## Review and freeze

The human review uses 100 training-only altered examples with known labels and
balanced class/recipe scheduling. It checks readability and approximate label
preservation. No synthetic alteration generator guarantees semantic equivalence.
If a row fails, fix the rule and regenerate/review before full training; document
the change. Record the review SHA-256 in the final freeze. Do not fabricate a
reviewer's name, decisions or final results.

The freeze binds model files, split bytes, source code, run manifest, main config,
and the reviewed generator. The evaluator reads the final test text only after
checking these identities. This is an accidental-leakage guard, not tamper-proof
research infrastructure. Do not continue tuning on the final scores.

## Compute and storage

The main CNN sweep has 12 configurations per augmentation condition using one
seed (24 candidate fits). The selected configuration is then trained on the other
two seeds (4 additional fits). The selected first-seed checkpoint is reused:
28 CNN fits total, not 72. Five logistic-regression variants each have 12 settings
(60 small fits). The majority classifier needs no fit. Development uses one
configuration and one seed, at most 3 CNN epochs, and cannot be frozen as main.

Search and checkpoints live under ignored `runs/`. Remove unselected search
checkpoints only after preserving metadata and a record of the selected settings.
Retain final selected checkpoints locally for the video and reproducibility.
