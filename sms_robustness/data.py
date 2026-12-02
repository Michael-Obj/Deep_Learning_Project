"""Download, audit, group near duplicates, and save fixed grouped splits."""
import hashlib
import io
import re
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from .common import read_json, sha256, stable_seed, write_json
from .alterations import alter, TRAIN_FAMILIES

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ARCHIVE_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def download_archive():
    """Try the current and legacy official UCI URLs; verify bytes in prepare."""
    failures = []
    urls = [URL, "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"]
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except (OSError, TimeoutError) as exc:
            failures.append(str(exc))
    raise ValueError("UCI download unavailable. Download its zip separately and use --archive. " + "; ".join(failures))


def template(text):
    text = text.lower()
    text = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text)).strip()


def grouped_ids(texts, similarity=.92):
    """Unsupervised grouping on all text before splitting, never model features.

    Exact normalized templates are joined. Templates >=20 characters are also
    joined at char 3--5 TF-IDF cosine >=.92, with length ratio >=.8. Components
    are transitive. This is conservative and does not certify every near duplicate.
    """
    canonical = [template(x) for x in texts]
    parent = list(range(len(texts)))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    first = {}
    for i, value in enumerate(canonical):
        if value in first:
            union(i, first[value])
        else:
            first[value] = i
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    x = vectorizer.fit_transform(canonical)
    for start in range(0, len(texts), 128):
        similarities = (x[start:start + 128] @ x.T).tocoo()
        keep = similarities.data >= similarity
        for a, b in zip(similarities.row[keep] + start, similarities.col[keep]):
            if a >= b:
                continue
            la, lb = len(canonical[a]), len(canonical[b])
            if min(la, lb) >= 20 and min(la, lb) / max(la, lb) >= .8:
                union(int(a), int(b))
    return [f"g{root(i):05d}" for i in range(len(texts))]


def load_split(data_dir, split):
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    return pd.read_csv(Path(data_dir) / "processed" / f"{split}.csv", keep_default_na=False)


def data_fingerprint(data_dir):
    return {s: sha256(Path(data_dir) / "processed" / f"{s}.csv")
            for s in ("train", "validation", "test")}


def prepare(data_dir, seed=2026, archive=None):
    data_dir = Path(data_dir)
    if (data_dir / "processed" / "audit.json").exists():
        raise FileExistsError("Data already prepared; use a new data directory to change the protocol")
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = Path(archive).read_bytes() if archive else download_archive()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != ARCHIVE_SHA256:
        raise ValueError("Dataset archive checksum changed; audit upstream data before proceeding")
    (raw_dir / "sms_spam_collection.zip").write_bytes(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines = z.read("SMSSpamCollection").decode("utf-8").splitlines()
    records, malformed = [], []
    for i, line in enumerate(lines):
        parts = line.split("\t", 1)
        if len(parts) != 2 or parts[0] not in ("ham", "spam") or not parts[1].strip():
            malformed.append(i + 1)
            continue
        label, text = parts
        records.append({"id": hashlib.sha256(text.encode()).hexdigest()[:20],
                        "text": text, "label": int(label == "spam")})
    full = pd.DataFrame(records)
    conflicting = set(full.groupby("text").label.nunique().loc[lambda x: x > 1].index)
    frame = full[~full.text.isin(conflicting)].drop_duplicates("text").sort_values("id").reset_index(drop=True)
    frame["group"] = grouped_ids(frame.text.tolist())
    folds = np.zeros(len(frame), dtype=int)
    cv = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(cv.split(frame.text, frame.label, frame.group)):
        folds[held] = fold
    frame["split"] = np.where(folds < 3, "test", np.where(folds < 6, "validation", "train"))
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "validation", "test"):
        part = frame[frame.split == split].drop(columns="split")
        if part.label.nunique() != 2:
            raise ValueError("Every partition must contain both classes")
        part.to_csv(processed / f"{split}.csv", index=False)
        counts[split] = {"messages": len(part), "ham": int((part.label == 0).sum()),
                         "spam": int(part.label.sum()), "groups": int(part.group.nunique())}
    assert frame.groupby("group").split.nunique().max() == 1
    audit = {"source": URL, "archive_sha256": checksum, "raw_valid_rows": len(full),
             "raw_class_counts": full.label.value_counts().to_dict(), "malformed_lines": malformed,
             "exact_unique_texts": int(full.text.nunique()), "conflicting_unique_texts": len(conflicting),
             "conflicting_rows_excluded": int(full.text.isin(conflicting).sum()),
             "duplicates_removed": len(full) - int(full.text.isin(conflicting).sum()) - len(frame),
             "usable_rows": len(frame), "groups": int(frame.group.nunique()),
             "largest_group": int(frame.group.value_counts().max()), "seed": seed,
             "group_rule": "normalized templates + char3-5 cosine >=0.92, length ratio >=0.8; transitive components",
             "split_rule": "StratifiedGroupKFold20: folds0-2 test,3-5 validation,6-19 training",
             "splits": counts, "fingerprint": data_fingerprint(data_dir)}
    write_json(processed / "audit.json", audit)
    frame[["id", "group", "split"]].to_csv(processed / "split_manifest.csv", index=False)
    return audit


def review_sheet(data_dir, path):
    """Create 100 train-only checks, balanced by class/family/severity where possible."""
    frame = load_split(data_dir, "train")
    records = []
    for i in range(100):
        label = i % 2
        family = TRAIN_FAMILIES[(i // 2) % 2]
        rate = (.05, .10)[(i // 4) % 2]
        eligible = []
        for row in frame[frame.label == label].itertuples():
            text, meta = alter(row.text, family, rate, stable_seed(712, row.id, family, rate))
            if meta["changed"]:
                eligible.append((row, text, meta))
        rng = np.random.default_rng(stable_seed(712, i))
        row, text, meta = eligible[int(rng.integers(len(eligible)))]
        records.append({"review_id": i, "id": row.id, "label": label, "family": family,
                        "severity": rate, "original": row.text, "altered": text, **meta,
                        "label_preserved": "", "readable": "", "reviewer": "", "notes": ""})
    path = Path(path)
    if path.exists():
        raise FileExistsError("Review sheet exists; refusing to erase review decisions")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)


def validate_review(data_dir, path):
    review = pd.read_csv(path, keep_default_na=False)
    if len(review) != 100 or review.review_id.nunique() != 100:
        raise ValueError("Complete the 100-example review sheet")
    for field in ("label_preserved", "readable"):
        if not review[field].astype(str).str.lower().isin(["yes", "true", "1"]).all():
            raise ValueError(f"Every {field} must be yes; investigate failed examples before freezing")
    if not review.reviewer.astype(str).str.strip().ne("").all():
        raise ValueError("Record a reviewer on every row")
    train = load_split(data_dir, "train").set_index("id")
    for row in review.itertuples():
        if row.id not in train.index or row.original != train.loc[row.id, "text"]:
            raise ValueError("Review must use original training messages")
        expected, _ = alter(row.original, row.family, row.severity, stable_seed(712, row.id, row.family, row.severity))
        if row.altered != expected or row.label != train.loc[row.id, "label"]:
            raise ValueError("Review content differs from the fixed alteration rules")
    return sha256(path)
