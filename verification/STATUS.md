# Version 0.1.1 verification status

- Both reported normalization/eligibility bugs are corrected. Reported numeric
  examples, leetspeak examples, terminal punctuation and URL protection are covered
  by regression tests.
- All 12 automated tests pass, including a synthetic end-to-end training,
  freeze/evaluation, paired-bootstrap and reload exercise.
- The checksum-verified real dataset and grouped split bytes are unchanged:
  3,620 training, 774 validation and 777 test messages (99 test spam).
- All baseline variants and both CNN variants completed a fresh real-data
  development run in `runs/development_v2`: one configuration/seed and three epochs.
  These are validation checks, not final test results. The short-run CNN still
  misses the illustrative spam-like demo messages; actual outputs retain the errors.
- A corrected 100-row training-only review has been regenerated and checked against
  the current generator. Human decisions and reviewer names are still blank.
- The main searches, human review, real final-test evaluation, isolated dependency
  installation, remote GitHub submission and recorded video remain pending.

`environment.json`, `test_summary.txt`, and the development tables/plots describe
this version. `archive/v0_1_0/` contains historical pre-fix verification and must
not be used as current evidence. Keep old checkpoints separate from the corrected
code, especially because the normalization preprocessing has changed.

The final evaluator now produces a nearest-training similarity distribution after
freeze. That diagnostic is tested on fixtures; no real final-test similarity audit
or predictive evaluation has been run. The one-point clean-F1 target is descriptive.

For the full run, create the source commit first and use a fresh run directory.
Each run captures its own commit, dirty flag and source fingerprint; historical
run provenance must not be rewritten to name a later commit.
