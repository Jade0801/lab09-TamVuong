"""Run every experiment and write the files in reports/ (and the model/ folder).

Full run:   python run_experiments.py
Smoke test: python run_experiments.py --quick   (tiny and fast; writes elsewhere)
"""

import argparse
import gc
import json
import time
from pathlib import Path

import pandas as pd

import baselines
import evaluate
import finetune
import prepare
import share
from tickets_data import LABELS

FULL = {
    "sizes": (50, 150, 400),
    "seeds": (0, 1, 2),
    "tune_size": 150,
    "tune_epochs": 6,
    "lr_grid": {
        "head_only": (1e-3, 3e-3, 1e-2),
        "full": (2e-5, 5e-5, 1e-4),
    },
}
QUICK = {
    "sizes": (20, 40, 60),
    "seeds": (0,),
    "tune_size": 40,
    "tune_epochs": 2,
    "lr_grid": {"head_only": (1e-3,), "full": (5e-5,)},
}
OWN_MESSAGES = Path("data/own_messages.csv")


def tune_finetuning(train, val, config, out_dir) -> dict:
    """Pick learning rate and epochs for each variant on the VALIDATION rows."""
    sample = prepare.sample_training_rows(train, config["tune_size"], seed=0)
    rows, chosen = [], {}
    for variant in finetune.VARIANTS:
        best = None
        for lr in config["lr_grid"][variant]:
            _, _, history = finetune.fine_tune(
                sample["text"],
                sample["label"],
                variant=variant,
                lr=lr,
                epochs=config["tune_epochs"],
                seed=0,
                val_texts=val["text"],
                val_labels=val["label"],
            )
            for row in history:
                rows.append({"variant": variant, "learning_rate": lr, **row})
                # highest validation accuracy; on a tie, fewer epochs
                key = (row["val_accuracy"], -row["epoch"])
                if best is None or key > best[0]:
                    best = (key, lr, row["epoch"])
            last = history[-1]["val_accuracy"]
            print(f"  tuned {variant} lr={lr}: val acc {last:.3f}")
        chosen[variant] = {"learning_rate": best[1], "epochs": best[2]}
    pd.DataFrame(rows).to_csv(out_dir / "tuning.csv", index=False)
    return chosen


def make_predictor(method, fitted):
    """Return a function that maps a list of texts to a list of labels."""
    if method.startswith("ft_"):
        model, tokenizer = fitted
        return lambda texts: finetune.predict_labels(model, tokenizer, texts)
    return lambda texts: list(fitted.predict(list(texts)))


def run_grid(train, val, settings, config):
    """Every method, every size, every seed: same sampled rows, same val rows."""
    results, log, kept = [], [], {}
    largest = max(config["sizes"])
    val_texts, val_labels = list(val["text"]), list(val["label"])

    def record(method, n, seed, predicted, seconds, lr=None, epochs=None):
        acc, f1 = evaluate.accuracy_and_f1(val_labels, predicted)
        results.append(
            {
                "method": method,
                "n_train": n,
                "seed": seed,
                "val_accuracy": acc,
                "val_macro_f1": f1,
                "learning_rate": lr,
                "epochs": epochs,
                "seconds": round(seconds, 1),
            }
        )
        print(f"  {method:13s} n={n:<4d} seed={seed}  val acc {acc:.3f}")

    for n in config["sizes"]:
        for seed in config["seeds"]:
            sample = prepare.sample_training_rows(train, n, seed)
            texts, labels = list(sample["text"]), list(sample["label"])
            keep = n == largest and seed == config["seeds"][0]

            start = time.time()
            majority = baselines.MajorityBaseline().fit(texts, labels)
            predicted = majority.predict(val_texts)
            record("majority", n, seed, predicted, time.time() - start)
            start = time.time()
            tfidf = baselines.fit_tfidf(texts, labels, seed)
            predicted = list(tfidf.predict(val_texts))
            record("tfidf", n, seed, predicted, time.time() - start)
            if keep:
                kept["majority"], kept["tfidf"] = majority, tfidf

            for variant in finetune.VARIANTS:
                method = f"ft_{variant}"
                lr = settings[variant]["learning_rate"]
                epochs = settings[variant]["epochs"]
                start = time.time()
                model, tokenizer, history = finetune.fine_tune(
                    texts,
                    labels,
                    variant=variant,
                    lr=lr,
                    epochs=epochs,
                    seed=seed,
                    val_texts=val_texts,
                    val_labels=val_labels,
                )
                predicted = finetune.predict_labels(model, tokenizer, val_texts)
                record(method, n, seed, predicted, time.time() - start, lr, epochs)
                for row in history:
                    log.append({"method": method, "n_train": n, "seed": seed, **row})
                if keep:
                    kept[method] = (model, tokenizer)
                else:
                    del model, tokenizer
                    gc.collect()
    return pd.DataFrame(results), pd.DataFrame(log), kept


def final_check(kept, summary, settings, config, splits, out_dir, model_dir) -> dict:
    """Choose on validation, then score the test rows ONCE (and the own messages)."""
    train, val, test = splits
    largest = max(config["sizes"])
    at_largest = summary[summary["n_train"] == largest].set_index("method")

    contenders = [m for m in at_largest.index if m != "majority"]
    final_method = max(contenders, key=lambda m: at_largest.loc[m, "acc_mean"])
    best_ft = max(
        (m for m in contenders if m.startswith("ft_")),
        key=lambda m: at_largest.loc[m, "acc_mean"],
    )
    print(f"Chosen on validation: {final_method} (best fine-tuned: {best_ft})")

    predictors = {m: make_predictor(m, fitted) for m, fitted in kept.items()}
    test_scores = {}
    for method, predict in predictors.items():
        predicted = predict(list(test["text"]))
        acc, f1 = evaluate.accuracy_and_f1(test["label"], predicted)
        test_scores[method] = {"accuracy": acc, "macro_f1": f1}
        if method == final_method:
            evaluate.plot_confusion_matrix(
                test["label"],
                predicted,
                out_dir / "confusion_matrix.png",
                f"{evaluate.METHOD_NAMES[method]} (test rows)",
            )

    own_scores = None
    if OWN_MESSAGES.exists():
        own = pd.read_csv(OWN_MESSAGES)
        own_scores = {}
        for method, predict in predictors.items():
            acc, f1 = evaluate.accuracy_and_f1(own["label"], predict(list(own["text"])))
            own_scores[method] = {"accuracy": acc, "macro_f1": f1, "n": len(own)}
    else:
        print(f"WARNING: {OWN_MESSAGES} not found, skipping your own messages.")

    final = {
        "largest_training_size": largest,
        "seed": config["seeds"][0],
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "final_method": final_method,
        "saved_model": best_ft,
        "settings": settings,
        "validation": {
            m: {
                "mean": float(at_largest.loc[m, "acc_mean"]),
                "min": float(at_largest.loc[m, "acc_min"]),
                "max": float(at_largest.loc[m, "acc_max"]),
            }
            for m in at_largest.index
        },
        "test": test_scores,
        "own_messages": own_scores,
        "label_order": LABELS,
    }
    (out_dir / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    model, tokenizer = kept[best_ft]
    share.save_model(model, tokenizer, model_dir)
    share.write_model_card(final, model_dir)
    print(f"Saved {best_ft} and its model card to {model_dir}/")
    return final


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny smoke test")
    parser.add_argument("--reports", default=None)
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args(argv)

    config = QUICK if args.quick else FULL
    out_dir = Path(args.reports or ("reports_quick" if args.quick else "reports"))
    model_dir = args.model_dir or ("model_quick" if args.quick else "model")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = prepare.load_tickets()
    train, val, test = prepare.split_tickets(frame)
    print(f"Rows: train {len(train)}, validation {len(val)}, test {len(test)}")

    print("Choosing learning rate and epochs on the validation rows...")
    settings = tune_finetuning(train, val, config, out_dir)
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    print("Chosen settings:", settings)

    print("Running the comparison grid...")
    results, log, kept = run_grid(train, val, settings, config)
    results.to_csv(out_dir / "results.csv", index=False)
    log.to_csv(out_dir / "training_log.csv", index=False)

    summary = evaluate.summarize(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    evaluate.plot_learning_curve(summary, out_dir / "learning_curve.png")
    print(summary.round(3).to_string(index=False))

    final_check(kept, summary, settings, config, (train, val, test), out_dir, model_dir)
    print("Finished. Look at the table and the curve before you write anything.")


if __name__ == "__main__":
    main()
