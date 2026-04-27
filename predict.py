"""
predict.py
Real-time inference: classify a single call transcript as fraud or normal.

Usage:
    python predict.py "Hello, your account is compromised. Share OTP immediately."
    python predict.py --interactive
"""

import os
import sys
import pickle
import argparse
import torch

sys.path.insert(0, os.path.dirname(__file__))

from utils.data_utils import preprocess_text, text_to_indices
from models import LHACL


MAX_LEN    = 128
EMBED_DIM  = 300
HIDDEN     = 150
VOCAB_PATH = "results/vocab.pkl"
MODEL_PATH = "saved_models/LHACL.pt"


def load_resources(vocab_path=VOCAB_PATH, model_path=MODEL_PATH, device="cpu"):
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(
            f"Vocab not found at {vocab_path}. Run train_all.py first.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_all.py first.")

    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)

    model = LHACL(len(vocab), EMBED_DIM, HIDDEN, num_heads=3,
                  kernel_sizes=(1, 2, 3, 4, 5), backbone="gru")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return vocab, model


def predict_text(text: str, vocab, model, device="cpu", threshold=0.5):
    cleaned = preprocess_text(text)
    indices = text_to_indices(cleaned, vocab, MAX_LEN)
    X = torch.tensor([indices], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(X)
        probs  = torch.softmax(logits, dim=-1)[0]

    fraud_prob  = probs[1].item()
    normal_prob = probs[0].item()
    label       = "FRAUD" if fraud_prob >= threshold else "NORMAL"
    confidence  = max(fraud_prob, normal_prob)

    return {
        "label":       label,
        "confidence":  round(confidence, 4),
        "fraud_prob":  round(fraud_prob, 4),
        "normal_prob": round(normal_prob, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Scam Sense — Single Call Predictor")
    parser.add_argument("text", nargs="?", default=None,
                        help="Call transcript text to classify")
    parser.add_argument("--interactive", action="store_true",
                        help="Run in interactive mode")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Fraud probability threshold (default 0.5)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")

    try:
        vocab, model = load_resources(device=device)
        model = model.to(device)
        print(f"[Model] LHACL loaded  (vocab size: {len(vocab)})\n")
    except FileNotFoundError as e:
        print(f"[Error] {e}")
        sys.exit(1)

    def classify(text):
        result = predict_text(text, vocab, model, device, args.threshold)
        print(f"\n  Text      : {text[:80]}{'...' if len(text) > 80 else ''}")
        print(f"  Prediction: {result['label']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Fraud prob: {result['fraud_prob']:.4f}  "
              f"Normal prob: {result['normal_prob']:.4f}\n")
        return result

    if args.interactive:
        print("=== Scam Sense — Interactive Mode (type 'quit' to exit) ===\n")
        while True:
            text = input("Enter call transcript: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text:
                classify(text)
    elif args.text:
        classify(args.text)
    else:
        # Demo
        demos = [
            "Hello, your bank account has been compromised. Share OTP to secure it.",
            "Your order has been shipped and will arrive in 2-3 business days.",
            "Congratulations, you won a prize. Pay 500 rupees processing fee first.",
            "Your appointment is confirmed for tomorrow at 10 AM. Have a good day.",
        ]
        print("=== Scam Sense — Demo Predictions ===\n")
        for text in demos:
            classify(text)


if __name__ == "__main__":
    main()
