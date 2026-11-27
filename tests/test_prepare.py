import pytest

import prepare
from tickets_data import LABELS, make_tickets


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_split_sizes_and_parts_do_not_overlap(seed):
    frame = make_tickets()
    train, val, test = prepare.split_tickets(frame, seed=seed)

    assert (len(train), len(val), len(test)) == (720, 240, 240)
    ids = [set(part["ticket_id"]) for part in (train, val, test)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
    assert len(ids[0] | ids[1] | ids[2]) == len(frame)

    overall = frame["label"].value_counts(normalize=True)
    for part in (train, val, test):
        share = part["label"].value_counts(normalize=True)
        for label in LABELS:
            assert abs(share[label] - overall[label]) < 0.02


def test_sample_has_right_size_keeps_labels_and_uses_training_rows_only():
    train, val, test = prepare.split_tickets(make_tickets())
    sample = prepare.sample_training_rows(train, 50, seed=3)

    assert len(sample) == 50
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["ticket_id"]) <= set(train["ticket_id"])
    assert not set(sample["ticket_id"]) & set(val["ticket_id"])
    assert not set(sample["ticket_id"]) & set(test["ticket_id"])
    assert sample["ticket_id"].is_unique


def test_sample_repeats_with_same_seed_and_rejects_bad_sizes():
    train, _, _ = prepare.split_tickets(make_tickets())
    first = prepare.sample_training_rows(train, 30, seed=1)
    again = prepare.sample_training_rows(train, 30, seed=1)
    assert list(first["ticket_id"]) == list(again["ticket_id"])
    with pytest.raises(ValueError):
        prepare.sample_training_rows(train, len(train) + 1, seed=1)
    with pytest.raises(ValueError):
        prepare.sample_training_rows(train, 2, seed=1)
