# Version 0.1.1

- Fixed normalization that removed separators in prices, ranges and phone numbers
  or decoded digit-starting times/ordinals. Separator removal now requires two
  neighboring letters; leetspeak decoding requires a letter-starting token.
- Fixed alteration eligibility near terminal punctuation and colons. Explicit
  URL/email masking protects links while retaining ordinary sentence-final words.
- Added regression cases for reported examples, URL protection and bootstrap sign.
- Added frozen-test nearest-training similarity diagnostics with an explicit
  representation definition; no claim of a perfect leakage detector.
- Recorded git dirty-worktree status alongside the existing commit/source hashes.
- Clarified the descriptive one-point F1 target, selection-seed reuse, runtime
  extrapolation and the direction of bootstrap F1-drop effects.
- Made the small attributed training review trackable for instructor inspection.
- Regenerated the blank review sheet and reran development verification in a new
  run directory. Original split bytes are unchanged; old run artifacts are retained
  locally, and pre-fix verification is labeled historical.

The main experiment and real-data final evaluation have not been run. Human review
is still required; no review decisions have been fabricated.
