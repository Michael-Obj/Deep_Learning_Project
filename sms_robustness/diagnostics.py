"""Descriptive nearest-training similarity, computed after final-test freeze."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .data import template


def cross_split_similarity(train, held):
    """Fit diagnostic-only TF-IDF on training templates, never predictive features.

    The duplicate grouper fits IDF on the whole corpus before splitting; this
    diagnostic fits on training only, so its .92 counts do NOT directly verify
    the grouper's threshold. High cosine is a flag to describe, not proof of a
    duplicate or permission to revise frozen splits based on final-test outcomes.
    """
    train_templates = [template(t) for t in train.text]
    held_templates = [template(t) for t in held.text]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    x = vectorizer.fit_transform(train_templates)
    q = vectorizer.transform(held_templates)
    records = []
    for start in range(0, len(held), 128):
        similarities = (q[start:start + 128] @ x.T).toarray()
        nearest = similarities.argmax(axis=1)
        scores = similarities.max(axis=1)
        for offset, (j, score) in enumerate(zip(nearest, scores)):
            i = start + offset
            a, b = len(held_templates[i]), len(train_templates[j])
            records.append({"id": str(held.id.iloc[i]), "nearest_train_id": str(train.id.iloc[j]),
                            "max_train_cosine": float(score),
                            "template_length_ratio": min(a, b) / max(a, b) if max(a, b) else 1.0})
    result = pd.DataFrame(records)
    summary = {"representation": "training-fitted TF-IDF char3-5 on normalized grouping templates",
               "held_messages": len(held), "training_messages": len(train),
               "quantiles": {str(q): float(result.max_train_cosine.quantile(q))
                             for q in [0, .25, .5, .75, .9, .95, .99, 1]},
               "counts_at_or_above": {str(t): int((result.max_train_cosine >= t).sum())
                                      for t in [.8, .9, .92, .95, .99]},
               "interpretation": "Descriptive similarity only; IDF differs from duplicate grouping; not a leakage certificate."}
    return result, summary
