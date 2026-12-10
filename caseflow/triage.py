"""Case triage model.

TF-IDF word n-grams + character n-grams (robust to typos and new wording) feeding a
calibrated logistic regression. The calibrated probability is the confidence used for routing:
anything below the threshold goes to a person instead of being automated.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


@dataclass
class TriageResult:
    category: str
    confidence: float
    runner_up: str
    runner_up_confidence: float


class CaseTriageModel:
    def __init__(self, confidence_threshold: float = 0.60):
        self.confidence_threshold = confidence_threshold
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ])
        clf = CalibratedClassifierCV(LogisticRegression(max_iter=2000, C=4.0), method="sigmoid", cv=3)
        self.pipeline = Pipeline([("features", features), ("clf", clf)])

    @staticmethod
    def _text(subject: str, description: str) -> str:
        return f"{subject} . {description}"

    def fit(self, texts: list[str], labels: list[str]) -> "CaseTriageModel":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, subject: str, description: str) -> TriageResult:
        probs = self.pipeline.predict_proba([self._text(subject, description)])[0]
        classes = self.pipeline.classes_
        order = probs.argsort()[::-1]
        return TriageResult(classes[order[0]], float(probs[order[0]]), classes[order[1]], float(probs[order[1]]))

    def needs_human(self, result: TriageResult) -> bool:
        return result.confidence < self.confidence_threshold

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "CaseTriageModel":
        with open(path, "rb") as f:
            return pickle.load(f)
