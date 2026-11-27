import pytest

import prepare
from tickets_data import LABELS, make_tickets

app = pytest.importorskip("app")  # skipped if gradio or torch is not installed
finetune = pytest.importorskip("finetune")


def test_app_scores_every_queue_and_they_sum_to_one_and_empty_text_is_handled():
    train, _, _ = prepare.split_tickets(make_tickets())
    sample = prepare.sample_training_rows(train, 8, seed=0)
    model, tokenizer, _ = finetune.fine_tune(
        sample["text"], sample["label"], variant="head_only", lr=1e-2, epochs=1
    )

    scores, message = app.score_text("I was charged twice", model, tokenizer)
    assert set(scores) == set(LABELS)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    assert "Suggested queue" in message

    for empty in ("", "   ", None):
        scores, message = app.score_text(empty, model, tokenizer)
        assert scores == {}
        assert message == app.EMPTY_MESSAGE
