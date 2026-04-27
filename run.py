#!/usr/bin/env python3
"""
run.py  —  Scam Sense Web Server
Starts the Flask backend that serves both the API and the frontend.

Usage:
    python run.py
    python run.py --port 8080
    python run.py --retrain      # re-train models before starting
"""

import os, sys, argparse

# ── CRITICAL: insert path and register classes in __main__ BEFORE app.py ──
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

# Pre-load pickle-serialised classes into __main__ namespace
from train_numpy import TFIDFVectorizer, LogisticRegressionNP   # noqa
import __main__
__main__.TFIDFVectorizer    = TFIDFVectorizer
__main__.LogisticRegressionNP = LogisticRegressionNP


def ensure_models():
    vec_path = os.path.join(BASE, "saved_models", "tfidf_vectorizer.pkl")
    clf_path = os.path.join(BASE, "saved_models", "logistic_regression.pkl")
    if not os.path.exists(vec_path) or not os.path.exists(clf_path):
        print("[Setup] Models not found — training now...")
        import train_numpy
        train_numpy.main()
    else:
        print("[Setup] Models found.")


def main():
    parser = argparse.ArgumentParser(description="Scam Sense Web Server")
    parser.add_argument("--port",    type=int, default=5000)
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--retrain", action="store_true",
                        help="Re-train models before starting")
    args = parser.parse_args()

    if args.retrain:
        print("[Setup] --retrain flag set, retraining...")
        import train_numpy
        train_numpy.main()
    else:
        ensure_models()

    from app import app
    url = f"http://localhost:{args.port}"
    print(f"""
  +----------------------------------------------+
  |          Scam Sense - NLP Fraud Detector     |
  |                                              |
  |  Frontend  ->  {url:<30} |
  |  API       ->  {url}/api/health{' '*13} |
  |                                              |
  |  Press Ctrl+C to stop                        |
  +----------------------------------------------+
""")
    app.run(debug=False, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
