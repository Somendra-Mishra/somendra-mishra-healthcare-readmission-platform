"""Text features from synthetic clinical notes (course Session 31).

Two complementary approaches are provided:

* **Keyword flags** — transparent, auditable, clinically interpretable.
* **TF-IDF** — sparse vector representation for the text-aware model variant.

The flags are preferred for the production model because a discharge planner
can act on "lives alone" but not on TF-IDF dimension 87.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

KEYWORDS: dict[str, list[str]] = {
    "lives_alone_flag": [
        "lives alone",
        "limited family support",
        "no family support",
        "alone at home",
    ],
    "noncompliance_flag": [
        "non-compliance",
        "noncompliance",
        "non compliance",
        "not taking medication",
        "missed medication",
        "poor adherence",
    ],
    "breathlessness_flag": [
        "shortness of breath",
        "dyspnoea",
        "dyspnea",
        "breathless",
    ],
    "polypharmacy_flag": [
        "polypharmacy",
        "high-risk medication",
        "medication reconciliation",
    ],
    "fall_risk_flag": [
        "fall risk",
        "unsteady gait",
        "falls",
    ],
    "smoking_flag": [
        "smoking cessation",
        "smoker",
        "tobacco",
    ],
}

NEGATION_WINDOW = 3
NEGATIONS = {"no", "not", "denies", "without", "never"}


def _has_negated_mention(text: str, phrase: str) -> bool:
    """Return True if every occurrence of ``phrase`` is negated nearby."""
    occurrences = [m.start() for m in re.finditer(re.escape(phrase), text)]
    if not occurrences:
        return False
    for position in occurrences:
        window = text[max(0, position - 40) : position].split()[-NEGATION_WINDOW:]
        if not any(word in NEGATIONS for word in window):
            return False
    return True


def extract_clinical_flags(text: Any) -> dict[str, int]:
    """Convert free text into auditable binary clinical flags."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return {name: 0 for name in KEYWORDS}
    lowered = str(text).lower()
    flags: dict[str, int] = {}
    for name, phrases in KEYWORDS.items():
        hit = 0
        for phrase in phrases:
            if phrase in lowered and not _has_negated_mention(lowered, phrase):
                hit = 1
                break
        flags[name] = hit
    return flags


def keyword_summary(texts: pd.Series) -> pd.DataFrame:
    """Prevalence of each clinical keyword across a corpus."""
    frame = texts.fillna("").astype(str).apply(extract_clinical_flags).apply(pd.Series)
    summary = pd.DataFrame(
        {
            "flag": frame.columns,
            "documents": [int(frame[c].sum()) for c in frame.columns],
            "prevalence_pct": [
                round(100 * float(frame[c].mean()), 2) for c in frame.columns
            ],
        }
    ).sort_values("documents", ascending=False)
    return summary.reset_index(drop=True)


def build_tfidf(
    texts: pd.Series,
    max_features: int = 150,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Fit TF-IDF on a note corpus and return a dense DataFrame plus the vectoriser."""
    corpus = texts.fillna("").astype(str)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words="english",
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus)
    dense = pd.DataFrame(
        matrix.toarray(),
        columns=[f"tfidf_{term}" for term in vectorizer.get_feature_names_out()],
        index=texts.index,
    )
    return dense, vectorizer


def top_terms(
    vectorizer: TfidfVectorizer, n: int = 20, by: str = "idf"
) -> pd.DataFrame:
    """Most informative terms, useful for the report's text-analysis section."""
    terms = vectorizer.get_feature_names_out()
    if by == "idf":
        weights = vectorizer.idf_
    else:
        weights = vectorizer.idf_
    frame = pd.DataFrame({"term": terms, "weight": weights})
    return frame.sort_values("weight", ascending=False).head(n).reset_index(drop=True)


def compare_text_approaches(texts: pd.Series) -> dict[str, Any]:
    """Quantify the trade-off between keyword flags and TF-IDF."""
    flags = texts.fillna("").astype(str).apply(extract_clinical_flags).apply(pd.Series)
    dense, vectorizer = build_tfidf(texts)
    return {
        "documents": int(len(texts)),
        "keyword_features": int(flags.shape[1]),
        "keyword_nonzero_pct": round(100 * float((flags.sum(axis=1) > 0).mean()), 2),
        "tfidf_features": int(dense.shape[1]),
        "tfidf_density_pct": round(100 * float((dense > 0).to_numpy().mean()), 2),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "note": (
            "Keyword flags are sparse but interpretable; TF-IDF is richer but "
            "harder to explain to a discharge planner. The production model uses "
            "keyword flags and documents TF-IDF as the experimental alternative."
        ),
    }


if __name__ == "__main__":
    from . import config

    notes = pd.read_csv(config.SILVER_DIR / "ehr_clinical_notes_clean.csv")
    print(keyword_summary(notes["note_text"]).to_string(index=False))
    print()
    print(compare_text_approaches(notes["note_text"]))
