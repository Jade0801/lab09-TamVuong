import numpy as np

import baselines
import prepare
from tickets_data import make_tickets


def test_tfidf_beats_most_common_label_on_validation_rows():
    train, val, _ = prepare.split_tickets(make_tickets())
    sample = prepare.sample_training_rows(train, 300, seed=0)

    majority = baselines.MajorityBaseline().fit(sample["text"], sample["label"])
    tfidf = baselines.fit_tfidf(sample["text"], sample["label"])

    truth = np.array(val["label"])
    majority_acc = np.mean(np.array(majority.predict(val["text"])) == truth)
    tfidf_acc = np.mean(np.array(tfidf.predict(list(val["text"]))) == truth)
    assert tfidf_acc > majority_acc + 0.2


def test_most_common_label_predicts_the_training_majority():
    model = baselines.MajorityBaseline().fit(["a", "b", "c"], ["x", "y", "y"])
    assert model.predict(["anything", "else"]) == ["y", "y"]
