"""Validation-only model selection. No function in this module loads test text."""
import itertools
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from threadpoolctl import threadpool_limits
from .alterations import augment_training, condition_frame, conditions
from .common import environment, read_json, sha256, source_hash, write_json
from .data import data_fingerprint, load_split
from .metrics import choose_threshold, metrics
from .models import CharacterCNN, CharacterEncoder, LinearTextModel, cnn_predict, set_seed

LINEAR_VARIANTS = ("word_plain", "word_aug", "char_plain", "char_aug", "normalized_plain")


def read_config(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    if not 1 <= config["search_limit"] <= 12 or len(config["training_seeds"]) < 1:
        raise ValueError("Invalid search budget or seeds")
    return config


def validation_data(frame, seed):
    return [condition_frame(frame, cond, seed)[0] for cond in conditions()]


def validation_score(y, probabilities):
    return choose_threshold(y, probabilities)


def linear_grid(kind, limit):
    ranges = [(3, 5), (2, 5)] if kind == "char" else [(1, 1), (1, 2)]
    return [{"C": c, "ngram_range": list(n), "class_weight": w}
            for c, n, w in itertools.product([.25, 1., 4.], ranges, [None, "balanced"])][:limit]


def cnn_grid(limit):
    return [{"learning_rate": lr, "dropout": drop, "filters": filters}
            for lr, drop, filters in itertools.product([.001, .003], [.2, .4], [32, 64, 96])][:limit]


def initialize_run(data_dir, run_dir, config_path):
    run_dir = Path(run_dir)
    config = read_config(config_path)
    spec = {"config": config, "config_sha256": sha256(config_path), "source_hash": source_hash(),
            "data_fingerprint": data_fingerprint(data_dir)}
    manifest = run_dir / "run.json"
    if manifest.exists():
        previous = read_json(manifest)
        if any(previous[k] != v for k, v in spec.items()):
            raise ValueError("Run configuration, source, or data changed. Use a new run directory.")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("Nonempty run directory has no valid run manifest")
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(manifest, {**spec, "environment": environment()})
    if (run_dir / "freeze.json").exists():
        raise ValueError("Run is frozen; use a new directory for changes")
    return config


def save_validation(path, frame, probabilities, threshold):
    rows = []
    for (name, *_), p in zip(conditions(), probabilities):
        rows.append({"condition": name, **metrics(frame.label.to_numpy(), p, threshold)})
    write_json(path / "validation_metrics.json", rows)


@threadpool_limits.wrap(limits=2)
def train_baselines(data_dir, run_dir, config_path):
    config = initialize_run(data_dir, run_dir, config_path)
    run_dir = Path(run_dir)
    train, valid = load_split(data_dir, "train"), load_split(data_dir, "validation")
    valid_texts = validation_data(valid, config["alteration_seed"])
    augmented = augment_training(train, config["augmentation_seed"])
    base = {"source_hash": source_hash(), "data_fingerprint": data_fingerprint(data_dir)}
    majority_dir = run_dir / "models" / "majority"
    write_json(majority_dir / "metadata.json", {**base, "kind": "majority", "variant": "majority", "seed": 0,
                                                "threshold": .5, "validation_score": 0.0, "training_seconds": 0.0})
    for variant in LINEAR_VARIANTS:
        target = run_dir / "models" / variant
        if (target / "metadata.json").exists():
            print(f"skip completed {variant}", flush=True)
            continue
        kind = variant.split("_")[0]
        fit_frame = augmented if variant.endswith("_aug") else train
        rows, best = [], None
        start = time.perf_counter()
        for index, params in enumerate(linear_grid(kind, config["search_limit"])):
            model = LinearTextModel(kind, params).fit(fit_frame.text.tolist(), fit_frame.label.to_numpy())
            probabilities = np.stack([model.predict_proba(texts) for texts in valid_texts])
            threshold, score = validation_score(valid.label.to_numpy(), probabilities)
            rows.append({"configuration": index, **params, "threshold": threshold, "validation_score": score})
            if best is None or score > best[0] + 1e-12:
                best = (score, threshold, params, model, probabilities)
            print(f"{variant} config {index + 1}: validation mean F1={score:.4f}", flush=True)
        target.mkdir(parents=True, exist_ok=True)
        score, threshold, params, model, probabilities = best
        joblib.dump(model, target / "model.joblib")
        pd.DataFrame(rows).to_csv(target / "search.csv", index=False)
        save_validation(target, valid, probabilities, threshold)
        write_json(target / "metadata.json", {**base, "kind": kind, "variant": variant, "seed": 0,
                   "params": params, "threshold": threshold, "validation_score": score,
                   "search_configurations": len(rows), "training_seconds": time.perf_counter() - start})


def fit_cnn(train, valid, encoder, params, config, seed, device, augmented, target):
    set_seed(seed, config["threads"])
    model = CharacterCNN(len(encoder.vocab) + 2, embedding_dim=config["embedding_dim"],
                         filters=params["filters"], dropout=params["dropout"]).to(device)
    # One reproducible augmented copy per original, held constant across epochs.
    fit_frame = augment_training(train, config["augmentation_seed"]) if augmented else train
    x, lengths = encoder.encode(fit_frame.text.tolist())
    labels = torch.tensor(fit_frame.label.to_numpy(), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, lengths, labels), batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    # ORIGINAL training class ratio is shared across augmentation conditions.
    pos_weight = float((train.label == 0).sum() / train.label.sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    valid_texts = validation_data(valid, config["alteration_seed"])
    best, stale, history = None, 0, []
    started = time.perf_counter()
    target.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total = 0.
        for batch_x, batch_len, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x.to(device), batch_len.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(batch_y)
        probabilities = np.stack([cnn_predict(model, encoder, texts, device) for texts in valid_texts])
        threshold, score = validation_score(valid.label.to_numpy(), probabilities)
        history.append({"epoch": epoch, "training_loss": total / len(labels),
                        "validation_score": score, "threshold": threshold})
        print(f"{target.name} epoch {epoch}: loss={total / len(labels):.4f}, val F1={score:.4f}", flush=True)
        pd.DataFrame(history).to_csv(target / "history.csv", index=False)
        if best is None or score > best["validation_score"] + 1e-12:
            best = {"validation_score": score, "threshold": threshold, "best_epoch": epoch}
            torch.save(model.state_dict(), target / "weights.pt")
            save_validation(target, valid, probabilities, threshold)
            stale = 0
        else:
            stale += 1
            if stale >= config["patience"]:
                break
    encoder.save(target / "encoder.json")
    return {**best, "seed": seed, "epochs_completed": len(history), "pos_weight": pos_weight,
            "params": params, "kind": "cnn", "architecture": {"embedding_dim": config["embedding_dim"],
             "filters": params["filters"], "dropout": params["dropout"], "kernels": [3, 5, 7]},
            "training_seconds": time.perf_counter() - started, "parameters": sum(p.numel() for p in model.parameters()),
            "max_length": encoder.max_length, "vocab_size": len(encoder.vocab) + 2,
            "source_hash": source_hash()}


def train_cnns(data_dir, run_dir, config_path, device="cpu"):
    config = initialize_run(data_dir, run_dir, config_path)
    train, valid = load_split(data_dir, "train"), load_split(data_dir, "validation")
    encoder = CharacterEncoder.fit(train.text.tolist(), config["max_length_cap"])
    run_dir = Path(run_dir)
    search_seed = config["training_seeds"][0]
    for variant in ("cnn_plain", "cnn_aug"):
        augmented = variant.endswith("_aug")
        rows = []
        for index, params in enumerate(cnn_grid(config["search_limit"])):
            target = run_dir / "search" / variant / f"config{index:02d}"
            if (target / "metadata.json").exists():
                meta = read_json(target / "metadata.json")
            else:
                meta = fit_cnn(train, valid, encoder, params, config, search_seed, device, augmented, target)
                write_json(target / "metadata.json", {**meta, "variant": variant})
            rows.append({"configuration": index, **params, **{k: meta[k] for k in ("validation_score", "threshold", "best_epoch")}})
        selected = max(range(len(rows)), key=lambda i: rows[i]["validation_score"])
        search_dir = run_dir / "search" / variant
        pd.DataFrame(rows).to_csv(search_dir / "search.csv", index=False)
        params = cnn_grid(config["search_limit"])[selected]
        import shutil
        for seed in config["training_seeds"]:
            target = run_dir / "models" / f"{variant}_seed{seed}"
            if (target / "metadata.json").exists():
                print(f"skip completed {target.name}", flush=True)
                continue
            if seed == search_seed:
                shutil.copytree(search_dir / f"config{selected:02d}", target, dirs_exist_ok=True)
                meta = read_json(target / "metadata.json")
            else:
                meta = fit_cnn(train, valid, encoder, params, config, seed, device, augmented, target)
            write_json(target / "metadata.json", {**meta, "variant": variant, "selected_configuration": selected,
                       "search_configurations": len(rows), "data_fingerprint": data_fingerprint(data_dir)})
