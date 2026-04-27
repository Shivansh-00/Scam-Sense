"""
utils/data_utils.py
Data generation, preprocessing, and dataset utilities for Scam Sense project.
"""

import random
import re
import string
import numpy as np
import pandas as pd
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.download('punkt_tab', quiet=True)
except:
    pass

# ── Synthetic data templates ────────────────────────────────────────────────

FRAUD_TEMPLATES = [
    "Hello, this is {official} calling from {bank}. Your account has been compromised. "
    "To secure your funds please provide your OTP and account number immediately.",

    "Congratulations! You have won a lottery prize of {amount} rupees. "
    "To claim your prize, pay a processing fee of {fee} rupees first.",

    "This is a legal notice. You have an outstanding loan of {amount}. "
    "To avoid arrest, transfer {fee} rupees to avoid legal action.",

    "Your parcel is held at customs. Pay {fee} rupees clearance fee to release it. "
    "Call back immediately or the parcel will be destroyed.",

    "Hi, I am from {bank} KYC department. Your account will be blocked in 24 hours. "
    "Please share your Aadhaar number, PAN card and OTP to update your KYC.",

    "Earn {amount} rupees daily from home. Just deposit {fee} rupees registration fee. "
    "Part time job, no experience needed, guaranteed income.",

    "Your electricity connection will be disconnected tonight. Pay {fee} rupees now. "
    "Call this number and share your account details to avoid disconnection.",

    "I am police officer. A case has been filed against you. "
    "Pay {fee} rupees fine immediately or you will be arrested within hours.",

    "Your credit card has suspicious activity. Share OTP and PIN to verify identity. "
    "This is urgent, account will be frozen if not verified in 10 minutes.",

    "Investment opportunity: guaranteed {amount} percent returns monthly. "
    "Send money now, limited slots available. Share bank details to proceed.",

    "Dear customer, your SIM card is expiring. To continue service, "
    "send your Aadhaar and OTP to verify your identity within 2 hours.",

    "Hello friend, I am stuck in {city}. My wallet was stolen. "
    "Please transfer {fee} rupees urgently. Will repay when I return.",
]

NORMAL_TEMPLATES = [
    "Hello, this is a reminder for your appointment tomorrow at 3 PM. "
    "Please confirm your attendance by replying to this message.",

    "Your order {order_id} has been shipped. Expected delivery in 2-3 business days. "
    "Track your package on our website.",

    "Thank you for shopping with us. Your bill of {amount} rupees has been paid successfully. "
    "Have a great day!",

    "Your subscription will renew on the 15th of this month. "
    "No action needed if you wish to continue your current plan.",

    "This is a reminder to complete your annual health checkup. "
    "Book an appointment at your nearest clinic at your convenience.",

    "Good morning! Today's weather forecast: sunny with a high of 32 degrees Celsius. "
    "Have a pleasant day ahead.",

    "Your electricity bill of {amount} rupees for the month is ready. "
    "Please pay before the due date to avoid late fees.",

    "Congratulations on your promotion! Your salary revision will be effective from next month. "
    "HR will share the updated offer letter shortly.",

    "Your bus pass has been renewed successfully for another six months. "
    "The updated pass is available for download on the app.",

    "Your restaurant reservation for {persons} persons at 7 PM tomorrow is confirmed. "
    "We look forward to serving you.",

    "Dear student, your hall ticket for the upcoming examination is now available. "
    "Download it from the student portal before the exam date.",

    "Your insurance premium of {amount} rupees has been received. "
    "Your policy is active and coverage continues without interruption.",
]

OFFICIALS  = ["Senior Officer", "Deputy Manager", "Executive", "Inspector", "Agent"]
BANKS      = ["State Bank", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Bank", "RBI"]
CITIES     = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad"]
AMOUNTS    = [5000, 10000, 25000, 50000, 1_00_000, 5_00_000]
FEES       = [500, 999, 1500, 2000, 5000]
ORDER_IDS  = [f"ORD{random.randint(100000,999999)}" for _ in range(20)]


def _fill(template: str, label: int) -> str:
    return template.format(
        official=random.choice(OFFICIALS),
        bank=random.choice(BANKS),
        amount=random.choice(AMOUNTS),
        fee=random.choice(FEES),
        city=random.choice(CITIES),
        order_id=random.choice(ORDER_IDS),
        persons=random.randint(2, 8),
    )


def generate_dataset(n_fraud: int = 3000, n_normal: int = 3000,
                     seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic fraud/normal call transcript dataset."""
    random.seed(seed)
    np.random.seed(seed)

    fraud_texts  = [_fill(random.choice(FRAUD_TEMPLATES), 1)  for _ in range(n_fraud)]
    normal_texts = [_fill(random.choice(NORMAL_TEMPLATES), 0) for _ in range(n_normal)]

    texts  = fraud_texts + normal_texts
    labels = [1] * n_fraud + [0] * n_normal

    df = pd.DataFrame({"text": texts, "label": labels})
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"[Dataset] Generated {len(df)} samples  "
          f"({n_fraud} fraud, {n_normal} normal)")
    return df


# ── Text preprocessing ───────────────────────────────────────────────────────

_STOP_WORDS = set(stopwords.words("english"))


def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """Lowercase, remove punctuation/digits, optionally strip stopwords."""
    text = text.lower()
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stopwords:
        tokens = text.split()
        tokens = [t for t in tokens if t not in _STOP_WORDS]
        text = " ".join(tokens)
    return text


def build_vocab(texts, max_vocab: int = 10_000):
    """Build a word → index vocabulary from a list of pre-tokenised texts."""
    counter: Counter = Counter()
    for t in texts:
        counter.update(t.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    print(f"[Vocab] Built vocabulary of size {len(vocab)}")
    return vocab


def text_to_indices(text: str, vocab: dict, max_len: int = 128) -> list:
    """Convert a text string to a list of vocab indices (padded / truncated)."""
    tokens = text.split()[:max_len]
    indices = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    # pad
    indices += [vocab["<PAD>"]] * (max_len - len(indices))
    return indices


# ── Split helper ─────────────────────────────────────────────────────────────

def train_val_test_split(df: pd.DataFrame,
                         train_ratio=0.6, val_ratio=0.25,
                         seed=42):
    """Stratified split into train / val / test."""
    from sklearn.model_selection import train_test_split
    X, y = df["text"].tolist(), df["label"].tolist()

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=1 - train_ratio, stratify=y, random_state=seed)
    rel_val = val_ratio / (1 - train_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=1 - rel_val, stratify=y_tmp, random_state=seed)

    print(f"[Split] Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
