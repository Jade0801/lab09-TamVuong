"""The two baselines: the most common label, and TF-IDF with logistic regression."""

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


class MajorityBaseline:
    """Always predicts the label that is most common in the training rows."""

    def fit(self, texts, labels):
        self.label_ = Counter(str(label) for label in labels).most_common(1)[0][0]
        return self

    def predict(self, texts) -> list[str]:
        return [self.label_] * len(list(texts))


def fit_tfidf(texts, labels, seed: int = 0) -> Pipeline:
    """TF-IDF (words and word pairs) followed by logistic regression."""
    model = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10.0, max_iter=1000, random_state=seed),
    )
    model.fit(list(texts), [str(label) for label in labels])
    return model
