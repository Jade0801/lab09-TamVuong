"""The Hugging Face Space: loads the fine-tuned model from the Hub."""

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# publish.py replaces this with your real "username/model-name".
MODEL_ID = "YOUR-USERNAME/lakeshore-ticket-sorter"
MAX_LENGTH = 64
EMPTY_MESSAGE = "Please type a support message first."
EXAMPLES = [
    ["Why was my card charged twice for one short ride?"],
    ["The brake lever feels loose and the front tyre is soft."],
    ["Every dock at the station near the library is full."],
    ["I cannot log in, the reset email never comes."],
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()


def classify(text):
    if text is None or not text.strip():
        return None, EMPTY_MESSAGE
    batch = tokenizer(
        [text], truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(**batch).logits, dim=-1)[0]
    scores = {model.config.id2label[i]: float(p) for i, p in enumerate(probabilities)}
    best = max(scores, key=scores.get)
    return scores, f"Suggested queue: {best} ({scores[best]:.0%})"


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=4, label="Support message"),
    outputs=[
        gr.Label(num_top_classes=4, label="Score for every queue"),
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
    demo.launch()
