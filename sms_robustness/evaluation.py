"""Frozen final-test evaluation and paired bootstrap comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from .alterations import condition_frame, conditions
from .common import read_json, sha256, source_hash, write_json
from .data import data_fingerprint, load_split, validate_review
from .metrics import mean_seed_f1, metrics, paired_bootstrap
from .models import load_artifact, set_seed
from .training import LINEAR_VARIANTS


def artifact_hashes(run_dir):
    run_dir = Path(run_dir)
    paths = sorted((run_dir / "models").rglob("*"))
    return {str(p.relative_to(run_dir)): sha256(p) for p in paths if p.is_file()}


def freeze(data_dir, run_dir, review_path):
    run_dir = Path(run_dir)
    if (run_dir / "freeze.json").exists():
        raise FileExistsError("Run already frozen")
    manifest = read_json(run_dir / "run.json")
    config = manifest["config"]
    if config["name"] != "main" or config["search_limit"] != 12 or len(config["training_seeds"]) != 3:
        raise ValueError("Only the complete main protocol can be frozen for final testing")
    if manifest["source_hash"] != source_hash() or manifest["data_fingerprint"] != data_fingerprint(data_dir):
        raise ValueError("Source/data differ from the training manifest")
    expected = ["majority", *LINEAR_VARIANTS]
    expected += [f"{v}_seed{s}" for v in ("cnn_plain", "cnn_aug") for s in config["training_seeds"]]
    for model_id in expected:
        meta = read_json(run_dir / "models" / model_id / "metadata.json")
        if meta["source_hash"] != source_hash() or meta["data_fingerprint"] != data_fingerprint(data_dir):
            raise ValueError(f"Stale artifact {model_id}")
        if model_id != "majority" and meta["search_configurations"] != 12:
            raise ValueError(f"Incomplete search {model_id}")
    review_hash = validate_review(data_dir, review_path)
    best_baseline = max(LINEAR_VARIANTS, key=lambda v: read_json(run_dir / "models" / v / "metadata.json")["validation_score"])
    write_json(run_dir / "freeze.json", {"source_hash": source_hash(), "data_fingerprint": data_fingerprint(data_dir),
                "config_sha256": manifest["config_sha256"], "run_manifest_sha256": sha256(run_dir / "run.json"),
                "review_sha256": review_hash, "models": expected, "artifacts": artifact_hashes(run_dir),
                "best_baseline_by_validation": best_baseline,
                "test_conditions": [list(x) for x in conditions(final=True)]})
    return {"frozen": True, "best_baseline_by_validation": best_baseline}


def evaluate(data_dir, run_dir, device="cpu"):
    run_dir = Path(run_dir)
    frozen = read_json(run_dir / "freeze.json")
    manifest = read_json(run_dir / "run.json")
    if (frozen["source_hash"] != source_hash() or frozen["data_fingerprint"] != data_fingerprint(data_dir)
            or frozen["artifacts"] != artifact_hashes(run_dir)
            or frozen["run_manifest_sha256"] != sha256(run_dir / "run.json")):
        raise ValueError("Frozen code, data, configuration or model artifact changed")
    output = run_dir / "evaluation"
    if output.exists():
        raise FileExistsError("Final evaluation already started. Inspect existing outputs; do not repeatedly tune on test results.")
    # All checks above precede opening final test messages.
    frame = load_split(data_dir, "test")
    output.mkdir()
    write_json(output / "evaluation_started.json", {"freeze_sha256": sha256(run_dir / "freeze.json")})
    from .diagnostics import cross_split_similarity
    similarity, similarity_summary = cross_split_similarity(load_split(data_dir, "train"), frame)
    similarity.to_csv(output / "cross_split_similarity.csv", index=False)
    write_json(output / "cross_split_similarity_summary.json", similarity_summary)
    config = manifest["config"]
    set_seed(config["training_seeds"][0], config["threads"])
    y = frame.label.to_numpy()
    condition_list = conditions(final=True)
    text_sets = {c[0]: condition_frame(frame, c, config["alteration_seed"]) for c in condition_list}
    # Audits expose no-op rates and effective severities due to integer rounding.
    audits = []
    for condition in condition_list:
        name, family, rate, scenario = condition
        texts, metadata = text_sets[name]
        for row, text, meta in zip(frame.itertuples(), texts, metadata):
            audits.append({"id": row.id, "group": row.group, "label": row.label,
                           "condition": name, "family": family, "requested_severity": rate,
                           "scenario": scenario, **meta})
    pd.DataFrame(audits).to_csv(output / "alteration_audit.csv", index=False)
    rows, prediction_rows, error_rows, predictions = [], [], [], {}
    for model_id in frozen["models"]:
        predict, meta = load_artifact(run_dir / "models" / model_id, device)
        predictions[model_id] = {}
        clean_f1 = None
        for name, family, rate, scenario in condition_list:
            texts, _ = text_sets[name]
            probabilities = predict(texts)
            pred = probabilities >= meta["threshold"]
            predictions[model_id][name] = pred
            numbers = metrics(y, probabilities, meta["threshold"])
            if name == "clean":
                clean_f1 = numbers["f1"]
            rows.append({"model_id": model_id, "variant": meta["variant"], "seed": meta["seed"],
                         "condition": name, "family": family, "severity": rate, "scenario": scenario,
                         "threshold": meta["threshold"], "clean_f1": clean_f1,
                         "f1_drop": clean_f1 - numbers["f1"], **numbers})
            for row, text, score, decision in zip(frame.itertuples(), texts, probabilities, pred):
                prediction_rows.append({"model_id": model_id, "condition": name, "id": row.id,
                                        "group": row.group, "label": row.label, "spam_score": float(score),
                                        "prediction": int(decision)})
                if decision != row.label:
                    error_rows.append({"model_id": model_id, "condition": name, "id": row.id,
                                       "label": row.label, "prediction": int(decision),
                                       "original": row.text, "input": text, "spam_score": float(score)})
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "metrics_per_seed.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(error_rows).to_csv(output / "errors.csv", index=False)
    numbers = ["f1", "f1_drop", "precision", "recall", "average_precision", "auroc", "ham_fpr", "accuracy"]
    summary = raw.groupby(["variant", "condition"], sort=False)[numbers].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    # One deterministic fit has no seed SD, rather than an invented zero uncertainty.
    summary.to_csv(output / "metrics_summary.csv")
    cnn_plain = [f"cnn_plain_seed{s}" for s in config["training_seeds"]]
    cnn_aug = [f"cnn_aug_seed{s}" for s in config["training_seeds"]]
    baseline = [frozen["best_baseline_by_validation"]]
    pairs = [("cnn_aug_minus_cnn_plain", cnn_aug, cnn_plain),
             ("cnn_aug_minus_best_baseline", cnn_aug, baseline),
             ("char_aug_minus_char_plain", ["char_aug"], ["char_plain"])]
    comparisons = []
    for label, a_ids, b_ids in pairs:
        for name, *_ in condition_list:
            a = np.stack([predictions[m][name] for m in a_ids])
            b = np.stack([predictions[m][name] for m in b_ids])
            base = {"comparison": label, "condition": name}
            settings = {"repetitions": config["bootstrap_repetitions"], "seed": config["bootstrap_seed"]}
            comparisons.append({**base, "effect": "absolute_f1_difference", **paired_bootstrap(y, frame.group, a, b, **settings)})
            if name != "clean":
                comparisons.append({**base, "effect": "f1_drop_difference",
                    **paired_bootstrap(y, frame.group, a, b, clean_a=np.stack([predictions[m]["clean"] for m in a_ids]),
                                       clean_b=np.stack([predictions[m]["clean"] for m in b_ids]), **settings)})
    pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False)
    write_json(output / "complete.json", {"freeze_sha256": sha256(run_dir / "freeze.json"),
                 "n_test": len(frame), "spam": int(y.sum()), "groups": int(frame.group.nunique()),
                 "note": "Mean per-seed metrics, not ensemble metrics. Pointwise intervals conditional on fixed split and seeds."})
    return raw
