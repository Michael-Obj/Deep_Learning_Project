# Training-only human review

This small, attributed training-only review is intended to be committed as
research evidence after the review required by the accepted proposal is complete.

`alteration_review.csv` contains 100 generated training-only examples. The
`label_preserved`, `readable`, and `reviewer` fields have intentionally not been
completed. Follow README's human-review instructions. These are UCI corpus
examples, not personal user messages. Dataset credit: Almeida and Hidalgo,
SMS Spam Collection, UCI, doi:10.24432/C5CC84, CC BY4.0.

After preparing the checksum-verified dataset with the default seed2026, copy
the reviewed CSV to `data/review/alteration_review.csv`. The freeze command
checks each original, generated alteration, class label and review decision.
After review, keep the same completed CSV here for instructor inspection. Do not
upload the full dataset or model checkpoints to GitHub.
