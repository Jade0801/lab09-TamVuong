"""Split the tickets once and draw small, stratified training samples."""

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

SPLIT_SEED = 42


def load_tickets() -> pd.DataFrame:
    """Return the 1,200 invented tickets (default arguments, same for everyone)."""
    return make_tickets()


def split_tickets(
    frame: pd.DataFrame, seed: int = SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        frame, test_size=0.40, stratify=frame["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest["label"], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def sample_training_rows(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw a stratified sample of n rows, using rows from `train` only."""
    n_labels = train["label"].nunique()
    if n > len(train):
        raise ValueError(f"Cannot draw {n} rows from {len(train)} training rows.")
    if n < n_labels:
        raise ValueError(f"Need at least {n_labels} rows to keep every label.")
    if n == len(train):
        return train.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample.reset_index(drop=True)
