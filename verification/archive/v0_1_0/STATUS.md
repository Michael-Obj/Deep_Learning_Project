# Verified implementation status

## Completed for this code package

- Parsed and followed the accepted project proposal, including its held-out
  spacing/20% tests, common validation rule, tuned baselines, and three CNN seeds.
- Downloaded and SHA-256-verified the official UCI archive. One network request
  encountered HTTP503; an official-archive retry succeeded. The downloader has
  an official legacy-URL fallback and an offline archive option.
- Prepared 5,171 usable messages after removing 403 exact duplicates from 5,574
  original rows; no conflicting exact-text labels were found.
- Saved grouped splits: training3,620 (458 spam), validation774 (96 spam),
  test777 (99 spam). No IDs, exact texts or near-duplicate groups cross splits.
- Passed all **8 automated tests**, including a full training/freeze/evaluate/
  bootstrap/reload workflow on small synthetic fixtures. Synthetic scores are
  not evidence of SMS classification quality.
- Trained all five LR variants and both CNN variants on real training data using
  the **development** configuration: one candidate per variant, one neural seed,
  and at most three epochs. Majority-ham is also available.
- Generated development training curves, reloaded saved artifacts and exercised
  CLI inference. The development CNN misses the two illustrative spam-like demo
  messages; the recorded output retains these failures. This is an execution
  check, not the finished model or a validated deployment system.
- Verified that the development run cannot be frozen as the final study.
- Verified editable package installation in the working Python3.12 CPU environment.

## Not completed or claimed

- The 100-example human review: its three decision/reviewer fields remain blank.
- Full 12-configuration searches and the three-seed main CNN experiments.
- Frozen final evaluation on the real SMS test partition, or final research conclusions.
- A fully isolated installation of all pinned dependencies from scratch. A CI
  workflow is included to exercise installation/tests when pushed to GitHub.
- Remote GitHub upload, repository link, or instructor access configuration.
- Final report, final presentation or recorded demonstration video.

## Evidence

`data_audit.json` records preparation counts and hashes. `environment.json`
records the actual working runtime. `test_summary.txt` records the successful
test run. `development_validation.csv` and `development_training_curves.png`
are explicitly validation-only development evidence. `development_demo_output.txt`
contains actual illustrative model outputs, including errors.

## Next actions

1. Review the supplied training-only sheet as described in README.
2. Resolve any alteration problems before the main study; source changes require
   a new run directory and repeatable checks.
3. Run main training, freeze and final evaluation in the documented order.
4. Interpret the resulting evidence before writing the report and presentation.
5. Upload the code to the intended GitHub repository and verify instructor access.
