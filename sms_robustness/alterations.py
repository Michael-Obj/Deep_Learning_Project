"""Deterministic, label-independent alterations with explicit eligible sites."""
import math
import re
import numpy as np
from .common import stable_seed

SUBSTITUTIONS = dict(zip("aeiost", "431057"))
PUNCTUATION = (".", "-", "*")
TRAIN_FAMILIES = ("substitution", "punctuation")

# Mask actual URL/email spans rather than excluding every period or colon next
# to a word. This retains ordinary sentence-final and colon-followed words.
PROTECTED_SPANS = re.compile(
    r"\b(?:(?:[a-z][a-z0-9+.-]*://)|mailto:|www\.)\S+"
    r"|(?<!\w)[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"
    r"|(?<![\w@])(?:[a-z0-9-]+\.)+[a-z]{2,}\b(?:[/:]\S*)?",
    re.IGNORECASE,
)


def eligible_words(text):
    """Return ordinary alphabetic word spans outside URLs/emails/identifiers."""
    protected = [m.span() for m in PROTECTED_SPANS.finditer(text)]
    for match in re.finditer(r"(?<![\w@/])([A-Za-z]{4,})(?![\w@/])", text):
        start, end = match.span()
        if not any(start < stop and end > begin for begin, stop in protected):
            yield start, end


def alter(text, family, severity, seed):
    """Edit ceil(severity * eligible_sites) original sites, minimum 1 if eligible.

    Only ASCII alphabetic tokens of length >=4 are eligible. Substitution sites
    are a/e/i/o/s/t; insertion sites are internal adjacent-letter boundaries.
    Pure numbers, URLs, and alphanumeric identifiers are not selected as tokens.
    Position choices are independent of model predictions and labels.
    """
    if family not in (*TRAIN_FAMILIES, "spacing") or not 0 < severity <= 1:
        raise ValueError("Invalid alteration family or severity")
    sites = []
    for start, end in eligible_words(text):
        if family == "substitution":
            sites.extend(i for i in range(start, end) if text[i].lower() in SUBSTITUTIONS)
        else:
            sites.extend(range(start + 1, end))
    n = min(len(sites), math.ceil(severity * len(sites)))
    rng = np.random.default_rng(seed)
    selected = sorted(rng.choice(sites, n, replace=False).tolist(), reverse=True) if n else []
    result = text
    for pos in selected:
        if family == "substitution":
            result = result[:pos] + SUBSTITUTIONS[text[pos].lower()] + result[pos + 1:]
        else:
            char = " " if family == "spacing" else str(rng.choice(PUNCTUATION))
            result = result[:pos] + char + result[pos:]
    return result, {"eligible": len(sites), "edits": n,
                    "effective_severity": n / len(sites) if sites else 0.0,
                    "changed": result != text}


def augment_training(frame, seed):
    """Keep originals; add one copy per message with balanced deterministic recipes."""
    copies = frame.copy()
    for i, row in enumerate(frame.itertuples()):
        rng = np.random.default_rng(stable_seed(seed, row.id, "recipe"))
        family = TRAIN_FAMILIES[int(rng.integers(2))]
        rate = (0.05, 0.10)[int(rng.integers(2))]
        copies.iloc[i, copies.columns.get_loc("text")] = alter(
            row.text, family, rate, stable_seed(seed, row.id, family, rate))[0]
    import pandas as pd
    return pd.concat([frame, copies], ignore_index=True)


def conditions(final=False):
    out = [("clean", "clean", 0.0, "clean")]
    recipes = [(f, .10) for f in TRAIN_FAMILIES]
    if final:
        recipes += [("spacing", .10)] + [(f, .20) for f in TRAIN_FAMILIES]
    for scenario in (("spam_only", "all_messages") if final else ("spam_only",)):
        for family, rate in recipes:
            out.append((f"{scenario}__{family}__{int(rate * 100)}", family, rate, scenario))
    return out


def condition_frame(frame, condition, seed):
    name, family, rate, scenario = condition
    texts, metadata = [], []
    for row in frame.itertuples():
        if name == "clean" or (scenario == "spam_only" and row.label == 0):
            text, meta = row.text, {"eligible": 0, "edits": 0, "effective_severity": 0., "changed": False}
        else:
            # Scenario deliberately omitted: spam gets the same paired alteration
            # in spam_only and all_messages, isolating the effect of altering ham.
            text, meta = alter(row.text, family, rate, stable_seed(seed, row.id, family, rate))
        texts.append(text)
        metadata.append(meta)
    return texts, metadata


def normalize_text(text):
    """Fixed cheap defense; intentionally does not undo the held-out spaces.

    Remove only .-* between two letters. Decode digits only in letter-starting
    tokens containing >=2 letters and <=50% digits. Preserve numeric separators,
    digit-starting times/ordinals, and all-numeric strings.
    This heuristic can damage some legitimate mixed identifiers; audit errors.
    """
    text = text.lower()
    text = re.sub(r"(?<=[a-z])[.\-*]+(?=[a-z])", "", text)
    table = str.maketrans("013457", "oieast")
    def convert(match):
        token = match.group()
        letters = sum(c.isalpha() for c in token)
        digits = sum(c.isdigit() for c in token)
        return token.translate(table) if token[0].isalpha() and letters >= 2 and 0 < digits <= len(token) / 2 else token
    return re.sub(r"[a-z0-9]+", convert, text)
