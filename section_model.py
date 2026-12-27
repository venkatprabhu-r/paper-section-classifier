"""Text-only section prediction with a transparent multinomial Naive Bayes model.

The model is trained on CoDiet-Gold-public v1.0 (Lain & Posma, 2025).
Data and attribution: https://doi.org/10.5281/zenodo.17610205
"""

from __future__ import annotations

from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re

LABELS = ("Introduction", "Methods", "Results", "Discussion")
MODEL_PATH = Path(__file__).resolve().parent / "models" / "section.json"
WORDS = re.compile(r"[A-Za-z]+")

# Leave even bare section headings out of the feature vocabulary. BioC titles,
# article identifiers, offsets, annotations and label fields are never inputs.
HEADING_WORDS = frozenset(
    "abstract abstracts intro introduction introductions material materials "
    "method methods methodology methodologies result results discussion "
    "discussions conclusion conclusions".split()
)


def tokenize(text: str) -> list[str]:
    """Keep English words. Split punctuation, numbers and non-ASCII characters."""
    return [
        token for word in WORDS.findall(text)
        if 2 <= len(word) <= 32 and (token := word.lower()) not in HEADING_WORDS
    ]


class SectionClassifier:
    """An offline classifier. Scores are natural-log joint scores up to a constant."""

    def __init__(self, model: dict):
        if model["format_version"] != 1 or tuple(model["labels"]) != LABELS:
            raise ValueError("Incompatible model format or label order")
        self.weights = model["weights"]
        self.priors = model["log_priors"]
        if not self.weights or any(
            len(vector) != len(LABELS) or not all(map(isfinite, vector))
            for vector in [self.priors, *self.weights.values()]
        ):
            raise ValueError("Expected a finite weight per section")

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> SectionClassifier:
        return cls(json.loads(Path(path).read_bytes()))

    def scores(self, words: list[str]) -> list[float] | None:
        """Accumulate once per known token, in order, as in the browser demo."""
        scores = list(self.priors)
        known = False
        for word in words:
            if word in self.weights:
                known = True
                for i, value in enumerate(self.weights[word]):
                    scores[i] += value
        return scores if known else None

    def predict(self, text: str) -> dict:
        """Return the best label, runner-up and words favouring the best label."""
        words = tokenize(text)
        scores = self.scores(words)
        if scores is None:
            return {"label": None, "known_tokens": 0, "reason": "No recognised words"}
        best, second, *_ = sorted(range(len(LABELS)), key=scores.__getitem__, reverse=True)
        counts = Counter(t for t in words if t in self.weights)
        gains = {
            w: n * (self.weights[w][best] - self.weights[w][second])
            for w, n in counts.items()
        }
        return {
            "label": LABELS[best],
            "runner_up": LABELS[second],
            "known_tokens": counts.total(),
            "log_score_margin": round(scores[best] - scores[second], 3),
            "words_favouring_prediction": [
                {"word": w, "contribution": round(gains[w], 3)}
                for w in sorted(gains, key=lambda w: (-gains[w], w))[:5]
                if gains[w] > 0
            ],
        }
