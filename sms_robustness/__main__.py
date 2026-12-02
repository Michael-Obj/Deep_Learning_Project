"""Command-line entry point; see README for the ordered research workflow."""
import argparse
import json
import sys
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description="Reproducible SMS spam robustness project")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Download/audit/group/split the UCI corpus")
    prepare.add_argument("--data-dir", default="data")
    prepare.add_argument("--seed", type=int, default=2026)
    prepare.add_argument("--archive", help="Offline copy of the exact UCI zip archive")
    review = sub.add_parser("review-sheet", help="Generate 100 training-only examples for human review")
    review.add_argument("--data-dir", default="data")
    review.add_argument("--output", default="data/review/alteration_review.csv")
    for name in ("train-baselines", "train-cnn", "freeze", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data-dir", default="data")
        cmd.add_argument("--run-dir", default="runs/main")
        if name.startswith("train"):
            cmd.add_argument("--config", default="configs/main.yaml")
        if name in ("train-cnn", "evaluate"):
            cmd.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        if name == "freeze":
            cmd.add_argument("--review", default="data/review/alteration_review.csv")
    plots = sub.add_parser("plot")
    plots.add_argument("--run-dir", default="runs/main")
    for name in ("predict", "demo"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--artifact", required=True, help="Locally trained model directory")
        if name == "predict":
            cmd.add_argument("--text", required=True)
        else:
            cmd.add_argument("--examples", action="store_true", help="Run three fixed illustrative messages")
    return parser


def prediction(predict, metadata, text):
    if not text.strip():
        raise ValueError("Message must not be empty")
    score = float(predict([text])[0])
    return {"message": text, "spam_score": score, "threshold": metadata["threshold"],
            "prediction": "spam" if score >= metadata["threshold"] else "ham",
            "model": metadata["variant"], "note": "Model score is not a calibrated real-world spam probability."}


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        from .data import prepare
        print(json.dumps(prepare(args.data_dir, args.seed, args.archive), indent=2))
    elif args.command == "review-sheet":
        from .data import review_sheet
        review_sheet(args.data_dir, args.output)
        print(f"Review 100 rows in {args.output}; record label_preserved, readable, reviewer and notes.")
    elif args.command == "train-baselines":
        from .training import train_baselines
        train_baselines(args.data_dir, args.run_dir, args.config)
    elif args.command == "train-cnn":
        from .training import train_cnns
        train_cnns(args.data_dir, args.run_dir, args.config, args.device)
    elif args.command == "freeze":
        from .evaluation import freeze
        print(json.dumps(freeze(args.data_dir, args.run_dir, args.review), indent=2))
    elif args.command == "evaluate":
        from .evaluation import evaluate
        frame = evaluate(args.data_dir, args.run_dir, args.device)
        print(frame[["model_id", "condition", "f1", "f1_drop"]].to_string(index=False))
    elif args.command == "plot":
        from .plots import plot_results
        plot_results(args.run_dir)
        print(f"Figures saved in {args.run_dir}/figures")
    else:
        from .models import load_artifact, set_seed
        set_seed(17)
        predict, metadata = load_artifact(args.artifact)
        if args.command == "predict":
            print(json.dumps(prediction(predict, metadata, args.text), indent=2))
        elif args.examples:
            examples = ["Are we still meeting for lunch tomorrow?",
                        "Congratulations! Claim your free cash prize now!",
                        "Congratulations! Claim your fr33 cash pr-ize now!"]
            for text in examples:
                print(json.dumps(prediction(predict, metadata, text), indent=2))
        else:
            print("Enter an SMS; an empty line exits. These predictions are illustrative, not an evaluation.")
            while True:
                try:
                    text = input("SMS> ")
                except EOFError:
                    break
                if not text.strip():
                    break
                print(json.dumps(prediction(predict, metadata, text), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
