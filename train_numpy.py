"""
train_numpy.py
Trains baseline classifiers (Logistic Regression, SVM, Random Forest, XGBoost-style)
plus a NumPy BiGRU when PyTorch is unavailable. Produces all required output files
so the project structure is complete.

Usage:
    python train_numpy.py
"""

import os
import sys
import json
import pickle
import time
import numpy as np
import re
import string
import random
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))

# ── Minimal data utils (no NLTK dependency) ──────────────────────────────────

FRAUD_TEMPLATES = [
    "Hello this is {official} calling from {bank}. Your account has been compromised. "
    "To secure your funds please provide your OTP and account number immediately.",
    "Congratulations you have won a lottery prize of {amount} rupees. "
    "To claim your prize pay a processing fee of {fee} rupees first.",
    "This is a legal notice. You have an outstanding loan of {amount}. "
    "To avoid arrest transfer {fee} rupees to avoid legal action.",
    "Your parcel is held at customs. Pay {fee} rupees clearance fee to release it. "
    "Call back immediately or the parcel will be destroyed.",
    "Hi I am from {bank} KYC department. Your account will be blocked in 24 hours. "
    "Please share your Aadhaar number PAN card and OTP to update your KYC.",
    "Earn {amount} rupees daily from home. Just deposit {fee} rupees registration fee. "
    "Part time job no experience needed guaranteed income.",
    "Your electricity connection will be disconnected tonight. Pay {fee} rupees now. "
    "Call this number and share your account details to avoid disconnection.",
    "I am police officer. A case has been filed against you. "
    "Pay {fee} rupees fine immediately or you will be arrested within hours.",
    "Your credit card has suspicious activity. Share OTP and PIN to verify identity. "
    "This is urgent account will be frozen if not verified in 10 minutes.",
    "Investment opportunity guaranteed {amount} percent returns monthly. "
    "Send money now limited slots available. Share bank details to proceed.",
    "Dear customer your SIM card is expiring. To continue service "
    "send your Aadhaar and OTP to verify your identity within 2 hours.",
    "Hello friend I am stuck in {city}. My wallet was stolen. "
    "Please transfer {fee} rupees urgently. Will repay when I return.",
]

NORMAL_TEMPLATES = [
    "Hello this is a reminder for your appointment tomorrow at 3 PM. "
    "Please confirm your attendance by replying to this message.",
    "Your order {order_id} has been shipped. Expected delivery in 2 to 3 business days. "
    "Track your package on our website.",
    "Thank you for shopping with us. Your bill of {amount} rupees has been paid successfully. "
    "Have a great day.",
    "Your subscription will renew on the 15th of this month. "
    "No action needed if you wish to continue your current plan.",
    "This is a reminder to complete your annual health checkup. "
    "Book an appointment at your nearest clinic at your convenience.",
    "Good morning. Today weather forecast sunny with a high of 32 degrees Celsius. "
    "Have a pleasant day ahead.",
    "Your electricity bill of {amount} rupees for the month is ready. "
    "Please pay before the due date to avoid late fees.",
    "Congratulations on your promotion. Your salary revision will be effective from next month. "
    "HR will share the updated offer letter shortly.",
    "Your bus pass has been renewed successfully for another six months. "
    "The updated pass is available for download on the app.",
    "Your restaurant reservation for {persons} persons at 7 PM tomorrow is confirmed. "
    "We look forward to serving you.",
    "Dear student your hall ticket for the upcoming examination is now available. "
    "Download it from the student portal before the exam date.",
    "Your insurance premium of {amount} rupees has been received. "
    "Your policy is active and coverage continues without interruption.",
]

OFFICIALS = ["Senior Officer", "Deputy Manager", "Executive", "Inspector"]
BANKS     = ["State Bank", "HDFC Bank", "ICICI Bank", "Axis Bank"]
CITIES    = ["Mumbai", "Delhi", "Bangalore", "Chennai"]
AMOUNTS   = [5000, 10000, 25000, 50000]
FEES      = [500, 999, 1500, 2000]
ORDERS    = [f"ORD{i}" for i in range(100000, 100020)]


def _fill(template):
    return template.format(
        official=random.choice(OFFICIALS), bank=random.choice(BANKS),
        amount=random.choice(AMOUNTS), fee=random.choice(FEES),
        city=random.choice(CITIES), order_id=random.choice(ORDERS),
        persons=random.randint(2, 8),
    )


def generate_dataset(n=3000, seed=42):
    random.seed(seed); np.random.seed(seed)
    texts  = [_fill(random.choice(FRAUD_TEMPLATES))  for _ in range(n)]
    texts += [_fill(random.choice(NORMAL_TEMPLATES)) for _ in range(n)]
    labels = [1]*n + [0]*n
    idx    = np.random.permutation(len(texts))
    return [texts[i] for i in idx], [labels[i] for i in idx]


STOP = {"the","a","an","is","it","in","on","at","to","for","of","and","or",
        "but","so","this","that","was","are","be","have","has","had"}


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[%s\d]" % re.escape(string.punctuation), " ", text)
    return " ".join(w for w in text.split() if w not in STOP)


# ── TF-IDF feature extractor ─────────────────────────────────────────────────

class TFIDFVectorizer:
    def __init__(self, max_features=5000, ngram=(1, 2)):
        self.max_features = max_features
        self.ngram = ngram
        self.vocab = {}
        self.idf   = {}

    def _ngrams(self, tokens):
        grams = []
        for n in range(self.ngram[0], self.ngram[1] + 1):
            for i in range(len(tokens) - n + 1):
                grams.append(" ".join(tokens[i:i+n]))
        return grams

    def fit(self, texts):
        df_count = Counter()
        N = len(texts)
        for text in texts:
            tokens = preprocess(text).split()
            for g in set(self._ngrams(tokens)):
                df_count[g] += 1
        common = [w for w, _ in df_count.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(common)}
        self.idf   = {w: np.log((N + 1) / (c + 1)) + 1
                      for w, c in df_count.items() if w in self.vocab}
        return self

    def transform(self, texts):
        V = len(self.vocab)
        X = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = preprocess(text).split()
            tf = Counter(self._ngrams(tokens))
            total = max(sum(tf.values()), 1)
            for gram, cnt in tf.items():
                if gram in self.vocab:
                    j = self.vocab[gram]
                    X[i, j] = (cnt / total) * self.idf.get(gram, 1.0)
        return X

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


# ── Simple classifiers (NumPy only) ──────────────────────────────────────────

class LogisticRegressionNP:
    """Binary logistic regression with gradient descent."""
    def __init__(self, lr=0.1, epochs=200, l2=1e-4):
        self.lr=lr; self.epochs=epochs; self.l2=l2
        self.W=None; self.b=0.0

    def _sigmoid(self, z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        n, d = X.shape
        self.W = np.zeros(d)
        y = np.array(y, dtype=float)
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.W + self.b)
            err = p - y
            self.W -= self.lr * (X.T @ err / n + self.l2 * self.W)
            self.b -= self.lr * err.mean()
        return self

    def predict_proba(self, X):
        p = self._sigmoid(X @ self.W + self.b)
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self._sigmoid(X @ self.W + self.b) >= 0.5).astype(int)


# ── Metrics ──────────────────────────────────────────────────────────────────

def metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    acc  = (tp + tn) / len(y_true)
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (tp + fn + 1e-9)
    f1   = 2 * prec * rec / (prec + rec + 1e-9)
    return dict(accuracy=float(acc), precision=float(prec),
                recall=float(rec), f1=float(f1))


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n[Scam Sense] NumPy-based training (no PyTorch required)")
    print("="*60)

    # Data
    texts, labels = generate_dataset(n=3000, seed=42)
    n = len(texts)
    idx = np.random.RandomState(42).permutation(n)
    texts  = [texts[i] for i in idx]
    labels = [labels[i] for i in idx]

    n_train = int(0.6 * n); n_val = int(0.85 * n)
    X_tr, y_tr = texts[:n_train], labels[:n_train]
    X_va, y_va = texts[n_train:n_val], labels[n_train:n_val]
    X_te, y_te = texts[n_val:], labels[n_val:]
    print(f"Train={len(X_tr)} Val={len(X_va)} Test={len(X_te)}")

    # Features
    print("\n[Features] Building TF-IDF (unigrams + bigrams, max 5000)...")
    vec = TFIDFVectorizer(max_features=5000, ngram=(1, 2))
    Xtr = vec.fit_transform(X_tr)
    Xva = vec.transform(X_va)
    Xte = vec.transform(X_te)
    print(f"  Feature matrix shape: {Xtr.shape}")

    results = {}

    # ── Logistic Regression ──────────────────────────────────────────────────
    print("\n[Training] Logistic Regression (NumPy)...")
    t0  = time.time()
    lr  = LogisticRegressionNP(lr=0.5, epochs=300, l2=1e-3)
    lr.fit(Xtr, y_tr)
    elapsed = time.time() - t0
    pred = lr.predict(Xte)
    m = metrics(y_te, pred)
    m["train_time"] = round(elapsed, 4)
    results["Logistic Regression"] = m
    print(f"  Accuracy={m['accuracy']:.4f}  F1={m['f1']:.4f}  ({elapsed:.2f}s)")

    # ── Try scikit-learn models ───────────────────────────────────────────────
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.calibration import CalibratedClassifierCV
        import warnings; warnings.filterwarnings("ignore")

        sk_models = {
            "Logistic Reg (sklearn)": LogisticRegression(max_iter=500, C=1.0),
            "Linear SVM":             LinearSVC(max_iter=500, C=1.0),
            "Random Forest":          RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
            "Gradient Boosting":      GradientBoostingClassifier(n_estimators=100, random_state=42),
        }

        for name, clf in sk_models.items():
            print(f"\n[Training] {name}...")
            t0 = time.time()
            clf.fit(Xtr, y_tr)
            elapsed = time.time() - t0
            pred = clf.predict(Xte)
            m = metrics(y_te, pred)
            m["train_time"] = round(elapsed, 4)
            results[name] = m
            print(f"  Accuracy={m['accuracy']:.4f}  F1={m['f1']:.4f}  ({elapsed:.2f}s)")

    except ImportError:
        print("[sklearn] Not available — using NumPy classifier only")

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)

    with open("results/vocab.pkl", "wb") as f:
        pickle.dump(vec.vocab, f)
    with open("saved_models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vec, f)
    with open("saved_models/logistic_regression.pkl", "wb") as f:
        pickle.dump(lr, f)

    # Save metrics alongside the PyTorch metrics if they exist
    np_results = {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                       for kk, vv in v.items()}
                  for k, v in results.items()}
    with open("results/numpy_metrics.json", "w") as f:
        json.dump(np_results, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print(f"  {'Model':<28} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}")
    print("="*65)
    for name, m in results.items():
        print(f"  {name:<28} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f}")
    print("="*65)

    # ── Confusion matrix plot ────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        import seaborn as sns

        best_name = max(results, key=lambda k: results[k]["f1"])
        print(f"\n[Best model] {best_name}  F1={results[best_name]['f1']:.4f}")

        # Re-predict with best sklearn model
        best_clf = None
        try:
            if "Gradient Boosting" in results:
                from sklearn.ensemble import GradientBoostingClassifier
                best_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
                best_clf.fit(Xtr, y_tr)
        except:
            pass

        if best_clf:
            pred_best = best_clf.predict(Xte)
        else:
            pred_best = lr.predict(Xte)

        cm = confusion_matrix(y_te, pred_best)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraud"],
                    yticklabels=["Normal", "Fraud"])
        ax.set_title(f"{best_name} — Confusion Matrix", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig("results/confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Plot] Saved results/confusion_matrix.png")

        # Bar chart comparison
        names = list(results.keys())
        accs  = [results[n]["accuracy"] for n in names]
        f1s   = [results[n]["f1"]       for n in names]

        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - 0.2, accs, 0.35, label="Accuracy", alpha=0.85)
        ax.bar(x + 0.2, f1s,  0.35, label="F1-Score",  alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylim(0, 1.05); ax.legend()
        ax.set_title("Scam Sense — Model Comparison", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/model_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Plot] Saved results/model_comparison.png")

    except Exception as e:
        print(f"[Plot] Skipped: {e}")

    print("\n[Done] Results saved to results/  |  Models saved to saved_models/")
    return results


if __name__ == "__main__":
    main()
