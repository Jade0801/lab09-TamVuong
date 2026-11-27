import pytest

import prepare
from tickets_data import LABELS, make_tickets

finetune = pytest.importorskip("finetune")  # skipped if torch is not installed


def tiny_rows(n=8):
    train, _, _ = prepare.split_tickets(make_tickets())
    sample = prepare.sample_training_rows(train, n, seed=0)
    return list(sample["text"]), list(sample["label"])


def test_tokenization_truncates_long_messages_and_keeps_labels():
    tokenizer = finetune.load_tokenizer()
    long_text = "bike " * 500
    encodings = finetune.tokenize_texts(tokenizer, [long_text, "short one"], 32)
    assert len(encodings["input_ids"][0]) == 32
    assert len(encodings["input_ids"][1]) < 32

    dataset = finetune.TicketDataset(
        encodings, finetune.labels_to_ids(["billing", "station"])
    )
    assert len(dataset) == 2
    assert dataset[0]["labels"] == finetune.LABEL2ID["billing"]
    assert dataset[1]["labels"] == finetune.LABEL2ID["station"]


def test_freezing_leaves_only_the_head_trainable():
    model = finetune.build_model("head_only", seed=0)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert trainable
    assert all(not name.startswith("distilbert.") for name in trainable)
    assert any(name.startswith("classifier") for name in trainable)
    assert frozen
    assert all(name.startswith("distilbert.") for name in frozen)


def test_head_only_training_changes_the_head_but_not_the_body():
    texts, labels = tiny_rows()
    reference = finetune.build_model("head_only", seed=0)
    body_before = finetune.body_weights(reference)
    head_before = finetune.head_weights(reference)

    trained, _, _ = finetune.fine_tune(
        texts, labels, variant="head_only", lr=1e-2, epochs=2, seed=0
    )
    body_after = finetune.body_weights(trained)
    head_after = finetune.head_weights(trained)

    assert body_before.keys() == body_after.keys()
    assert all((body_before[k] == body_after[k]).all() for k in body_before)
    assert any((head_before[k] != head_after[k]).any() for k in head_before)


def test_full_fine_tuning_changes_the_body():
    texts, labels = tiny_rows()
    reference = finetune.build_model("full", seed=0)
    body_before = finetune.body_weights(reference)

    trained, _, _ = finetune.fine_tune(
        texts, labels, variant="full", lr=5e-5, epochs=1, seed=0
    )
    body_after = finetune.body_weights(trained)
    assert any((body_before[k] != body_after[k]).any() for k in body_before)


def test_same_seed_repeats_a_run():
    texts, labels = tiny_rows()
    probe = ["my card was charged twice", "the dock is full", "cannot log in"]
    runs = []
    for _ in range(2):
        model, tokenizer, _ = finetune.fine_tune(
            texts, labels, variant="full", lr=5e-5, epochs=1, seed=7
        )
        runs.append(finetune.predict_proba(model, tokenizer, probe))
    assert runs[0] == pytest.approx(runs[1], abs=1e-4)


def test_fine_tuned_model_can_memorize_a_very_small_batch():
    texts, labels = tiny_rows()
    model, tokenizer, history = finetune.fine_tune(
        texts, labels, variant="full", lr=1e-4, epochs=20, seed=0, batch_size=8
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert finetune.predict_labels(model, tokenizer, texts) == labels


def test_saved_model_reloads_and_gives_the_same_prediction(tmp_path):
    share = pytest.importorskip("share")
    texts, labels = tiny_rows()
    model, tokenizer, _ = finetune.fine_tune(
        texts, labels, variant="head_only", lr=1e-2, epochs=1, seed=0
    )
    probe = ["my card was charged twice", "the dock is full"]
    before = finetune.predict_proba(model, tokenizer, probe)

    share.save_model(model, tokenizer, tmp_path / "saved")
    reloaded, reloaded_tokenizer = finetune.load_classifier(str(tmp_path / "saved"))
    after = finetune.predict_proba(reloaded, reloaded_tokenizer, probe)

    assert before == pytest.approx(after, abs=1e-5)
    assert list(before.argmax(axis=1)) == list(after.argmax(axis=1))
    assert len(LABELS) == before.shape[1]
