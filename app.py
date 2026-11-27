"""Gradio app for local use: type a support message, see a score for every queue."""

import gradio as gr

import finetune
from tickets_data import LABELS

MODEL_DIR = "model"
EMPTY_MESSAGE = "Please type a support message first."
EXAMPLES = [
    ["Why was my card charged twice for one short ride?"],
    ["The brake lever feels loose and the front tyre is soft."],
    ["Every dock at the station near the library is full."],
    ["I cannot log in, the reset email never comes."],
]


def score_text(text, model, tokenizer):
    """Return ({queue: probability}, message). An empty text gives no scores."""
    if text is None or not text.strip():
        return {}, EMPTY_MESSAGE
    probabilities = finetune.predict_proba(model, tokenizer, [text])[0]
    scores = {label: float(p) for label, p in zip(LABELS, probabilities, strict=True)}
    best = max(scores, key=scores.get)
    return scores, f"Suggested queue: {best} ({scores[best]:.0%})"


def build_app(model, tokenizer) -> gr.Interface:
    def handle(text):
        scores, message = score_text(text, model, tokenizer)
        return (scores or None), message

    return gr.Interface(
        fn=handle,
        inputs=gr.Textbox(lines=4, label="Support message"),
        outputs=[
            gr.Label(num_top_classes=len(LABELS), label="Score for every queue"),
            gr.Textbox(label="Result"),
        ],
        title="Lakeshore ticket sorter",
        description=(
            "Suggests a support queue. Trained on invented messages for a "
            "classroom lab, not on real customers."
        ),
        examples=EXAMPLES,
    )


if __name__ == "__main__":
    loaded_model, loaded_tokenizer = finetune.load_classifier(MODEL_DIR)
    build_app(loaded_model, loaded_tokenizer).launch()
