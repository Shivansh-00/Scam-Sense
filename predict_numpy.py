"""
predict_numpy.py
Single call transcript inference using the saved TF-IDF + sklearn/NumPy models.
Works without PyTorch.

Usage:
    python predict_numpy.py "Your account is compromised. Share OTP now."
    python predict_numpy.py --interactive
"""

import os, sys, pickle, argparse, re, string

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Must import TFIDFVectorizer and LogisticRegressionNP so pickle can deserialise them
from train_numpy import TFIDFVectorizer, LogisticRegressionNP

STOP = {"the","a","an","is","it","in","on","at","to","for","of","and","or",
        "but","so","this","that","was","are","be","have","has","had"}

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[%s\d]" % re.escape(string.punctuation), " ", text)
    return " ".join(w for w in text.split() if w not in STOP)


def load_resources():
    base = os.path.dirname(__file__)
    vec_path = os.path.join(base, "saved_models", "tfidf_vectorizer.pkl")
    clf_path = os.path.join(base, "saved_models", "logistic_regression.pkl")
    if not os.path.exists(vec_path) or not os.path.exists(clf_path):
        raise FileNotFoundError("Run train_numpy.py first to generate models.")
    with open(vec_path, "rb") as f: vec = pickle.load(f)
    with open(clf_path, "rb") as f: clf = pickle.load(f)
    return vec, clf


def classify(text, vec, clf):
    import numpy as np
    X  = vec.transform([text])
    import math
    def sigmoid(z): return 1 / (1 + math.exp(-max(-500, min(500, z))))
    score      = float(np.dot(X, clf.W).item() + clf.b)
    fraud_prob = sigmoid(score)
    normal_prob= 1 - fraud_prob
    label      = "FRAUD" if fraud_prob >= 0.5 else "NORMAL"
    confidence = max(fraud_prob, normal_prob)
    return dict(label=label, confidence=round(confidence,4),
                fraud_prob=round(fraud_prob,4), normal_prob=round(normal_prob,4))


def show(text, result):
    print(f"\n  Text      : {text[:90]}{'...' if len(text)>90 else ''}")
    print(f"  Prediction: {result['label']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Fraud prob: {result['fraud_prob']:.4f}   Normal prob: {result['normal_prob']:.4f}\n")


def main():
    parser = argparse.ArgumentParser(description="Scam Sense Predictor")
    parser.add_argument("text", nargs="?", default=None)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    vec, clf = load_resources()
    print(f"[Model] TF-IDF + Logistic Regression loaded  (vocab={len(vec.vocab)})\n")

    if args.interactive:
        print("=== Scam Sense — Interactive Mode (type 'quit' to exit) ===\n")
        while True:
            t = input("Enter call transcript: ").strip()
            if t.lower() in ("quit","exit","q"): break
            if t: show(t, classify(t, vec, clf))
    elif args.text:
        show(args.text, classify(args.text, vec, clf))
    else:
        demos = [
            "Hello your bank account has been compromised share OTP to secure it",
            "Your order has been shipped and will arrive in 2 to 3 business days",
            "Congratulations you won a prize pay 500 rupees processing fee first",
            "Your appointment is confirmed for tomorrow at 10 AM have a good day",
        ]
        print("=== Scam Sense — Demo Predictions ===\n")
        for t in demos:
            show(t, classify(t, vec, clf))

if __name__ == "__main__":
    main()
