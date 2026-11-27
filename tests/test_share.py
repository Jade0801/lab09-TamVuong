import share


def _final():
    scores = {"accuracy": 0.8, "macro_f1": 0.78}
    return {
        "largest_training_size": 400,
        "seed": 0,
        "saved_model": "ft_full",
        "settings": {
            "full": {"learning_rate": 5e-5, "epochs": 3},
            "head_only": {"learning_rate": 1e-3, "epochs": 4},
        },
        "validation": {
            "majority": {"mean": 0.3, "min": 0.3, "max": 0.3},
            "tfidf": {"mean": 0.8, "min": 0.78, "max": 0.82},
            "ft_full": {"mean": 0.82, "min": 0.8, "max": 0.84},
        },
        "test": {"majority": scores, "tfidf": scores, "ft_full": scores},
        "own_messages": {"ft_full": {"accuracy": 0.7, "macro_f1": 0.7, "n": 40}},
    }


def test_model_card_has_required_headings_and_settings_block():
    card = share.build_model_card(_final())
    assert card.startswith("---\n")
    assert "license:" in card
    assert "base_model: distilbert/distilbert-base-uncased" in card
    assert "pipeline_tag: text-classification" in card
    for heading in share.REQUIRED_HEADINGS:
        assert f"\n## {heading}\n" in card


def test_model_card_shows_baselines_next_to_model_and_says_text_was_invented():
    card = share.build_model_card(_final())
    assert "Most common label" in card
    assert "TF-IDF + logistic regression" in card
    assert "DistilBERT, whole model" in card
    assert "400 training" in card
    assert "invented" in card.split("## Limitations")[1]
