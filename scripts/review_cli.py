"""Record your own judgments on the 100-row alteration review sheet.

Shows one example at a time and asks two yes/no questions. It does not guess
or pre-fill anything: every answer comes from you. Progress is saved after each
row, and re-running resumes at the first unreviewed row.

Usage (from the repository root):
    python scripts/review_cli.py --reviewer "Your Name"
"""
import argparse
import sys

import pandas as pd

QUESTIONS = (
    ("label_preserved",
     "Would a person still give this the SAME label (spam/ham) as the original?"),
    ("readable",
     "Could a person still read and understand the altered message?"),
)


def ask_yes_no(prompt):
    while True:
        answer = input(f"{prompt} [y/n, q to save and quit]: ").strip().lower()
        if answer in ("y", "yes"):
            return "yes"
        if answer in ("n", "no"):
            return "no"
        if answer in ("q", "quit"):
            return None
        print("Please type y, n or q.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="data/review/alteration_review.csv")
    parser.add_argument("--reviewer", required=True, help="Your name, recorded on each row")
    args = parser.parse_args()
    if not args.reviewer.strip():
        parser.error("--reviewer must not be empty")

    # dtype=str keeps every other column byte-for-byte as generated.
    review = pd.read_csv(args.path, dtype=str, keep_default_na=False)
    pending = review.index[(review.label_preserved == "") | (review.readable == "")]
    print(f"{len(review) - len(pending)} of {len(review)} rows already reviewed; {len(pending)} left.\n")

    for position in pending:
        row = review.loc[position]
        kind = "SPAM" if row["label"] == "1" else "HAM (legitimate)"
        print("=" * 78)
        print(f"Row {row['review_id']} of {len(review) - 1}   original label: {kind}   "
              f"alteration: {row['family']} at {row['severity']}")
        print(f"ORIGINAL: {row['original']}")
        print(f"ALTERED : {row['altered']}")
        answers = {}
        for field, question in QUESTIONS:
            result = ask_yes_no(question)
            if result is None:
                review.to_csv(args.path, index=False)
                print("\nSaved. Re-run the same command to continue.")
                return
            answers[field] = result
        note = input("Note (optional, press Enter to skip): ").strip()
        review.loc[position, ["label_preserved", "readable", "reviewer", "notes"]] = [
            answers["label_preserved"], answers["readable"], args.reviewer.strip(), note]
        review.to_csv(args.path, index=False)  # save after every row

    failed = review[(review.label_preserved != "yes") | (review.readable != "yes")]
    print("\nAll 100 rows reviewed.")
    if len(failed):
        print(f"{len(failed)} row(s) were marked 'no': {', '.join(failed.review_id)}.")
        print("The freeze command will refuse these by design. Investigate them before freezing.")
    else:
        print("Every row passed. You can now run: python -m sms_robustness freeze")


if __name__ == "__main__":
    sys.exit(main())
