"""
utils/metrics.py
Evaluation metrics for Scam Sense.
"""

from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, classification_report,
                              confusion_matrix)
import numpy as np


def compute_metrics(y_true, y_pred, label_names=None):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1)


def print_report(y_true, y_pred, model_name="Model"):
    m = compute_metrics(y_true, y_pred)
    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Report")
    print(f"{'='*50}")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-Score : {m['f1']:.4f}")
    print(f"{'='*50}\n")
    print(classification_report(y_true, y_pred,
                                target_names=["Normal", "Fraud"],
                                zero_division=0))
    return m
