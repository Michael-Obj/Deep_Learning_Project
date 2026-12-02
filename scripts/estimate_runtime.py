"""Extrapolate from a finished CNN candidate; never infer or manufacture accuracy."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("metadata", type=Path, help="Finished CNN candidate metadata.json")
parser.add_argument("--remaining-fits", type=int, default=27)
parser.add_argument("--max-epochs", type=int, default=25)
args = parser.parse_args()
meta = json.loads(args.metadata.read_text())
if args.remaining_fits < 0 or args.max_epochs < 1 or meta.get("epochs_completed", 0) < 1:
    parser.error("Use valid counts and metadata from a completed CNN fit")
per_epoch = meta["training_seconds"] / meta["epochs_completed"]
print(json.dumps({"observed_epochs": meta["epochs_completed"],
                  "observed_seconds": meta["training_seconds"],
                  "observed_seconds_per_epoch": per_epoch,
                  "remaining_fits": args.remaining_fits,
                  "equal_cost_full_epoch_estimate_hours": per_epoch * args.max_epochs * args.remaining_fits / 3600,
                  "qualification": "Rough equal-cost extrapolation, not an upper bound. More filters and augmentation increase cost; early stopping reduces it."}, indent=2))
