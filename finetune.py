"""Fine-tune DistilBERT for four-way ticket classification, and predict with it."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from tickets_data import LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 64
VARIANTS = ("head_only", "full")
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (head initialisation, dropout, shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_texts(tokenizer, texts, max_length: int = MAX_LENGTH):
    """Tokenize and truncate. No padding here: the collator pads each batch."""
    return tokenizer(list(texts), truncation=True, max_length=max_length)


def labels_to_ids(labels) -> list[int]:
    return [LABEL2ID[str(label)] for label in labels]


class TicketDataset(Dataset):
    """Tokenized messages (and optional integer labels) for a DataLoader."""

    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict:
        item = {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
        }
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def freeze_body(model) -> None:
    """Freeze the DistilBERT body so that only the new head is trained."""
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False


def build_model(variant: str, seed: int):
    """Pretrained DistilBERT with a new 4-way head (initialised with `seed`)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if variant == "head_only":
        freeze_body(model)
    return model


def body_weights(model) -> dict:
    """Copies of every weight in the pretrained body (names start 'distilbert.')."""
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith("distilbert.")
    }


def head_weights(model) -> dict:
    """Copies of every weight in the new head (pre_classifier and classifier)."""
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not name.startswith("distilbert.")
    }


def predict_proba(
    model, tokenizer, texts, batch_size: int = 32, max_length: int = MAX_LENGTH
) -> np.ndarray:
    """Probability of every queue (columns follow LABELS) for every text."""
    texts = list(texts)
    device = next(model.parameters()).device
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**batch).logits
            chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not chunks:
        return np.zeros((0, len(LABELS)))
    return np.concatenate(chunks)


def predict_labels(model, tokenizer, texts) -> list[str]:
    probabilities = predict_proba(model, tokenizer, texts)
    return [ID2LABEL[int(i)] for i in probabilities.argmax(axis=1)]


def fine_tune(
    train_texts,
    train_labels,
    variant: str = "full",
    lr: float = 5e-5,
    epochs: int = 3,
    seed: int = 0,
    val_texts=None,
    val_labels=None,
    batch_size: int = 16,
    max_length: int = MAX_LENGTH,
):
    """Train with our own loop. Returns (model, tokenizer, history).

    history has one row per epoch: the mean training loss and, when validation
    rows are given, the validation accuracy after that epoch.
    """
    train_texts = list(train_texts)
    tokenizer = load_tokenizer()
    model = build_model(variant, seed)  # seeds the new head
    device = get_device()
    model.to(device)

    dataset = TicketDataset(
        tokenize_texts(tokenizer, train_texts, max_length),
        labels_to_ids(train_labels),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=DataCollatorWithPadding(tokenizer),  # pads to longest in batch
        generator=torch.Generator().manual_seed(seed),  # seeds the shuffling
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if variant == "head_only":
            model.distilbert.eval()  # frozen body: no dropout noise in its features
        total_loss, seen = 0.0, 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            size = len(batch["labels"])
            total_loss += loss.item() * size
            seen += size
        row = {"epoch": epoch, "train_loss": total_loss / seen}
        if val_texts is not None:
            predicted = predict_labels(model, tokenizer, val_texts)
            truth = [str(label) for label in val_labels]
            row["val_accuracy"] = float(np.mean(np.array(predicted) == np.array(truth)))
        history.append(row)
    return model, tokenizer, history


def load_classifier(source: str):
    """Load a saved model and its tokenizer (a folder, or a Hub repository id)."""
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    return model, tokenizer
