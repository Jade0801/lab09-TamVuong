"""Save the fine-tuned model and write its model card."""

import json
from pathlib import Path

REQUIRED_HEADINGS = ("Intended use", "Training data", "Results", "Limitations")
METHOD_NAMES = {
    "majority": "Most common label",
    "tfidf": "TF-IDF + logistic regression",
    "ft_head_only": "DistilBERT, head only",
    "ft_full": "DistilBERT, whole model",
}


def save_model(model, tokenizer, model_dir) -> None:
    """Write the model and tokenizer files into model_dir."""
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)


def _results_table(final: dict) -> str:
    lines = [
        "| Method | Validation accuracy (mean, range over seeds) "
        "| Test accuracy | Test macro F1 |",
        "|---|---|---|---|",
    ]
    for method, name in METHOD_NAMES.items():
        if method not in final["validation"]:
            continue
        val = final["validation"][method]
        test = final["test"][method]
        lines.append(
            f"| {name} | {val['mean']:.3f} ({val['min']:.3f} to {val['max']:.3f}) "
            f"| {test['accuracy']:.3f} | {test['macro_f1']:.3f} |"
        )
    return "\n".join(lines)


def build_model_card(final: dict) -> str:
    """The README of the model repository, built from reports/final.json."""
    n = final["largest_training_size"]
    saved = METHOD_NAMES[final["saved_model"]]
    settings = final["settings"][final["saved_model"].removeprefix("ft_")]
    own = final.get("own_messages")
    own_line = ""
    if own and final["saved_model"] in own:
        scores = own[final["saved_model"]]
        own_line = (
            f"\nOn 40 messages written by the author, this model scored "
            f"{scores['accuracy']:.3f} accuracy.\n"
        )
    return f"""---
license: mit
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
language: en
---

# Lakeshore ticket sorter

{saved}: a fine-tuned DistilBERT that suggests one of four support queues
(billing, bike_fault, station, account) for a short bike-share message.

## Intended use

A classroom demonstration of fine-tuning a small pretrained model and comparing it
with simple baselines. It is not meant for real customer support.

## Training data

{n} training messages drawn from 1,200 invented Lakeshore Bike Share support
messages (stratified 60/20/20 split, fixed seed). Learning rate
{settings["learning_rate"]}, {settings["epochs"]} epochs, chosen on the
validation rows.

## Results

All methods used the same {n} training examples and the same rows. Validation
numbers are the mean and range over seeds. Test numbers are one run (seed
{final["seed"]}), scored once.

{_results_table(final)}
{own_line}
## Limitations

The training text was invented. It repeats a small set of sentence patterns, so
scores here are probably higher than they would be on real customer messages. About
one message in eight does not name its topic, so no model can reach 100%. Do not use
this model for real decisions.
"""


def write_model_card(final: dict, model_dir) -> Path:
    path = Path(model_dir) / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_model_card(final), encoding="utf-8")
    return path


def main() -> None:
    """Rewrite the model card from reports/final.json."""
    final = json.loads(Path("reports/final.json").read_text(encoding="utf-8"))
    print("Wrote", write_model_card(final, "model"))


if __name__ == "__main__":
    main()
