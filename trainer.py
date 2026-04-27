"""
trainer.py
Generic training + evaluation loop for all Scam Sense models.
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.metrics import compute_metrics


class Trainer:
    def __init__(self, model, device, lr=1e-4, batch_size=128):
        self.model     = model.to(device)
        self.device    = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()
        self.batch_size = batch_size

    # ── helpers ──────────────────────────────────────────────────────────────

    def _loader(self, dataset, shuffle=True):
        return DataLoader(dataset, batch_size=self.batch_size,
                          shuffle=shuffle, num_workers=0)

    def _run_epoch(self, loader, train=True):
        self.model.train(train)
        total_loss, preds_all, labels_all = 0., [], []

        with torch.set_grad_enabled(train):
            for X, y in loader:
                X, y = X.to(self.device), y.to(self.device)
                logits = self.model(X)
                loss   = self.criterion(logits, y)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * len(y)
                preds_all.extend(logits.argmax(1).cpu().tolist())
                labels_all.extend(y.cpu().tolist())

        n    = len(labels_all)
        m    = compute_metrics(labels_all, preds_all)
        return total_loss / n, m

    # ── public API ───────────────────────────────────────────────────────────

    def fit(self, train_dataset, val_dataset, epochs=10, verbose=True):
        train_loader = self._loader(train_dataset, shuffle=True)
        val_loader   = self._loader(val_dataset,   shuffle=False)

        history = {"train_loss": [], "val_loss": [],
                   "train_acc": [],  "val_acc": [],
                   "train_f1": [],   "val_f1": []}
        best_val_f1 = 0.0
        best_state  = None

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_m = self._run_epoch(train_loader, train=True)
            va_loss, va_m = self._run_epoch(val_loader,   train=False)
            elapsed = time.time() - t0

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_m["accuracy"])
            history["val_acc"].append(va_m["accuracy"])
            history["train_f1"].append(tr_m["f1"])
            history["val_f1"].append(va_m["f1"])

            if va_m["f1"] > best_val_f1:
                best_val_f1 = va_m["f1"]
                best_state  = {k: v.cpu().clone()
                               for k, v in self.model.state_dict().items()}

            if verbose:
                print(f"Epoch {epoch:02d}/{epochs}  "
                      f"train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  "
                      f"val_acc={va_m['accuracy']:.4f}  val_f1={va_m['f1']:.4f}  "
                      f"({elapsed:.1f}s)")

        # restore best weights
        if best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()})
        return history

    def evaluate(self, test_dataset):
        loader = self._loader(test_dataset, shuffle=False)
        t0 = time.time()
        loss, metrics = self._run_epoch(loader, train=False)
        elapsed = time.time() - t0
        return metrics, elapsed

    def predict(self, dataset):
        loader = self._loader(dataset, shuffle=False)
        self.model.eval()
        preds = []
        with torch.no_grad():
            for X, _ in loader:
                X = X.to(self.device)
                logits = self.model(X)
                preds.extend(logits.argmax(1).cpu().tolist())
        return preds
