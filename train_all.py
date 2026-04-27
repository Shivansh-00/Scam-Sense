"""
train_all.py
Train all Scam Sense models (baselines + LHACL) and save results.

Usage:
    python train_all.py [--epochs 10] [--quick]
"""

import os
import sys
import time
import json
import pickle
import argparse
import numpy as np
import torch

# ── allow running from the project root ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_utils  import (generate_dataset, preprocess_text,
                                build_vocab, train_val_test_split)
from utils.dataset     import ScamDataset
from utils.metrics     import compute_metrics, print_report
from models            import TextCNN, BiLSTM, BiGRU, BiLSTM_ATT, BiGRU_ATT, RCNN, LHACL
from trainer           import Trainer


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train all Scam Sense models")
    p.add_argument("--epochs",   type=int, default=10,
                   help="Number of training epochs (default 10)")
    p.add_argument("--quick",    action="store_true",
                   help="Quick mode: 3 epochs, smaller data for smoke test")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--no_save",  action="store_true",
                   help="Skip saving model weights (saves disk space)")
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    EPOCHS     = 3 if args.quick else args.epochs
    N_SAMPLES  = 1000 if args.quick else 3000   # per class
    MAX_LEN    = 64  if args.quick else 128
    EMBED_DIM  = 100 if args.quick else 300
    HIDDEN     = 64  if args.quick else 150
    BATCH_SIZE = 64

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] Using: {device}")
    print(f"[Config] epochs={EPOCHS}, samples/class={N_SAMPLES}, "
          f"embed_dim={EMBED_DIM}, hidden={HIDDEN}, max_len={MAX_LEN}\n")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    df = generate_dataset(n_fraud=N_SAMPLES, n_normal=N_SAMPLES, seed=args.seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = \
        train_val_test_split(df, seed=args.seed)

    # Preprocess
    X_train_p = [preprocess_text(t) for t in X_train]
    X_val_p   = [preprocess_text(t) for t in X_val]
    X_test_p  = [preprocess_text(t) for t in X_test]

    # Vocabulary
    vocab = build_vocab(X_train_p, max_vocab=10_000)
    V = len(vocab)

    # Datasets
    ds_train = ScamDataset(X_train, y_train, vocab, MAX_LEN)
    ds_val   = ScamDataset(X_val,   y_val,   vocab, MAX_LEN)
    ds_test  = ScamDataset(X_test,  y_test,  vocab, MAX_LEN)

    # ── 2. Model registry ────────────────────────────────────────────────────
    def make_models():
        return {
            "CNN":        TextCNN(V, EMBED_DIM, num_filters=HIDDEN,
                                  kernel_sizes=(1,2,3,4,5)),
            "BiLSTM":     BiLSTM(V, EMBED_DIM, HIDDEN),
            "BiGRU":      BiGRU(V, EMBED_DIM, HIDDEN),
            "BiLSTM-ATT": BiLSTM_ATT(V, EMBED_DIM, HIDDEN),
            "BiGRU-ATT":  BiGRU_ATT(V, EMBED_DIM, HIDDEN),
            "RCNN":       RCNN(V, EMBED_DIM, HIDDEN),
            "LHACL":      LHACL(V, EMBED_DIM, HIDDEN, num_heads=3,
                                 kernel_sizes=(1,2,3,4,5), backbone="gru"),
        }

    models = make_models()

    # ── 3. Train + evaluate all models ───────────────────────────────────────
    os.makedirs("results",       exist_ok=True)
    os.makedirs("saved_models",  exist_ok=True)

    all_results = {}
    all_history = {}

    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")

        trainer = Trainer(model, device, lr=1e-4, batch_size=BATCH_SIZE)
        history = trainer.fit(ds_train, ds_val, epochs=EPOCHS, verbose=True)

        metrics, test_time = trainer.evaluate(ds_test)
        preds = trainer.predict(ds_test)

        print_report(y_test, preds, model_name=name)

        all_results[name] = {
            "accuracy":  metrics["accuracy"],
            "precision": metrics["precision"],
            "recall":    metrics["recall"],
            "f1":        metrics["f1"],
            "test_time": round(test_time, 4),
        }
        all_history[name] = history

        # Save model weights
        if not args.no_save:
            torch.save(model.state_dict(),
                       f"saved_models/{name.replace('-','_')}.pt")

    # ── 4. Summary table ─────────────────────────────────────────────────────
    print("\n" + "="*75)
    print(f"  {'Model':<15} {'Accuracy':>10} {'Precision':>10} "
          f"{'Recall':>10} {'F1':>10} {'Test(s)':>10}")
    print("="*75)
    for name, m in all_results.items():
        flag = "  ← proposed" if name == "LHACL" else ""
        print(f"  {name:<15} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>10.4f} {m['test_time']:>10.4f}{flag}")
    print("="*75)

    # ── 5. Save artefacts ────────────────────────────────────────────────────
    with open("results/metrics.json",  "w") as f:
        json.dump(all_results, f, indent=2)
    with open("results/history.pkl",   "wb") as f:
        pickle.dump(all_history, f)
    with open("results/vocab.pkl",     "wb") as f:
        pickle.dump(vocab, f)

    print("\n[Done] Results saved to results/  |  Models saved to saved_models/")

    # ── 6. Plot training curves (if matplotlib available) ────────────────────
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = plt.cm.tab10.colors

        for i, (name, hist) in enumerate(all_history.items()):
            c = colors[i % len(colors)]
            axes[0].plot(hist["val_acc"], label=name, color=c, linewidth=1.8)
            axes[1].plot(hist["val_f1"],  label=name, color=c, linewidth=1.8)

        for ax, title, ylabel in zip(
                axes,
                ["Validation Accuracy", "Validation F1-Score"],
                ["Accuracy", "F1"]):
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        plt.suptitle("Scam Sense — Training Curves", fontsize=15, fontweight="bold")
        plt.tight_layout()
        plt.savefig("results/training_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Plot] Saved results/training_curves.png")
    except Exception as e:
        print(f"[Plot] Skipped: {e}")

    # ── 7. Confusion matrix for LHACL ────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        import seaborn as sns

        # Re-predict with LHACL
        lhacl_model = models["LHACL"]
        trainer_lhacl = Trainer(lhacl_model, device, batch_size=BATCH_SIZE)
        preds_lhacl = trainer_lhacl.predict(ds_test)

        cm = confusion_matrix(y_test, preds_lhacl)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraud"],
                    yticklabels=["Normal", "Fraud"])
        ax.set_title("LHACL — Confusion Matrix", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig("results/lhacl_confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Plot] Saved results/lhacl_confusion_matrix.png")
    except Exception as e:
        print(f"[ConfMatrix] Skipped: {e}")

    return all_results


if __name__ == "__main__":
    main()
