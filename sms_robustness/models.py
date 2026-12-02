"""Compact character CNN plus TF-IDF/logistic-regression adapters."""
import random
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .alterations import normalize_text
from .common import read_json, write_json


def set_seed(seed, threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


class CharacterEncoder:
    def __init__(self, vocab, max_length):
        self.vocab, self.max_length = vocab, max_length

    @classmethod
    def fit(cls, texts, max_cap=512):
        # Vocabulary and quantile are based on ORIGINAL training text only.
        vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(texts))))}
        length = max(7, min(max_cap, int(np.ceil(np.quantile([len(x) for x in texts], .99)))))
        return cls(vocab, length)

    def encode(self, texts):
        x = torch.zeros((len(texts), self.max_length), dtype=torch.long)
        lengths = []
        for i, text in enumerate(texts):
            ids = [self.vocab.get(c, 1) for c in text[:self.max_length]]
            lengths.append(len(ids))
            x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return x, torch.tensor(lengths, dtype=torch.long)

    def save(self, path):
        write_json(path, {"vocab": self.vocab, "max_length": self.max_length})

    @classmethod
    def load(cls, path):
        return cls(**read_json(path))


class CharacterCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, filters=64, dropout=.3, kernels=(3, 5, 7)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.kernels = tuple(kernels)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim, filters, k) for k in kernels])
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * len(kernels), 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x).transpose(1, 2)
        pools = []
        for kernel, conv in zip(self.kernels, self.convs):
            features = torch.relu(conv(embedded))
            # Mask all-padding convolution windows before global max pooling.
            valid = (lengths - kernel + 1).clamp(min=1)
            mask = torch.arange(features.shape[-1], device=x.device)[None, :] < valid[:, None]
            features = features.masked_fill(~mask[:, None, :], torch.finfo(features.dtype).min)
            pools.append(features.max(dim=-1).values)
        return self.output(self.dropout(torch.cat(pools, dim=1))).squeeze(1)


class LinearTextModel:
    def __init__(self, kind, params):
        self.kind = kind
        self.vectorizer = TfidfVectorizer(
            analyzer="char" if kind == "char" else "word",
            ngram_range=tuple(params["ngram_range"]), lowercase=kind != "char",
            min_df=1, max_features=60000, sublinear_tf=True,
            preprocessor=normalize_text if kind == "normalized" else None)
        self.classifier = LogisticRegression(C=params["C"], class_weight=params["class_weight"],
                                             max_iter=2000, solver="liblinear", random_state=17)

    def fit(self, texts, labels):
        self.classifier.fit(self.vectorizer.fit_transform(texts), labels)
        return self

    def predict_proba(self, texts):
        return self.classifier.predict_proba(self.vectorizer.transform(texts))[:, 1]


def cnn_predict(model, encoder, texts, device="cpu", batch_size=128):
    model.eval()
    x, lengths = encoder.encode(texts)
    output = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            logits = model(x[start:start + batch_size].to(device), lengths[start:start + batch_size].to(device))
            output.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(output)


def load_artifact(path, device="cpu"):
    """Only open artifacts you trained or otherwise trust (joblib is executable)."""
    import joblib
    path = Path(path)
    meta = read_json(path / "metadata.json")
    if meta["kind"] == "cnn":
        encoder = CharacterEncoder.load(path / "encoder.json")
        model = CharacterCNN(len(encoder.vocab) + 2, **meta["architecture"]).to(device)
        model.load_state_dict(torch.load(path / "weights.pt", map_location=device, weights_only=True))
        return lambda texts: cnn_predict(model, encoder, texts, device), meta
    if meta["kind"] == "majority":
        return lambda texts: np.zeros(len(texts)), meta
    model = joblib.load(path / "model.joblib")
    return model.predict_proba, meta
