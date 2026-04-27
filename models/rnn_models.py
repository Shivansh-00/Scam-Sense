"""
models/rnn_models.py
BiLSTM, BiGRU, BiLSTM-ATT, BiGRU-ATT, and RCNN baselines.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Attention helper ─────────────────────────────────────────────────────────

class ScaledDotAttention(nn.Module):
    """Simple token-level additive attention."""
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, 1)

    def forward(self, H):
        # H: (B, L, 2*H)
        scores = self.attn(H).squeeze(-1)          # (B, L)
        weights = torch.softmax(scores, dim=-1)    # (B, L)
        ctx = (weights.unsqueeze(-1) * H).sum(1)  # (B, 2*H)
        return ctx


# ── BiLSTM ───────────────────────────────────────────────────────────────────

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=150,
                 num_classes=2, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, (hn, _) = self.lstm(emb)
        # concatenate last forward and backward hidden states
        h = torch.cat([hn[-2], hn[-1]], dim=-1)   # (B, 2*H)
        return self.fc(self.dropout(h))


# ── BiGRU ────────────────────────────────────────────────────────────────────

class BiGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=150,
                 num_classes=2, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_size, batch_first=True,
                          bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, hn = self.gru(emb)
        h = torch.cat([hn[-2], hn[-1]], dim=-1)
        return self.fc(self.dropout(h))


# ── BiLSTM-ATT ───────────────────────────────────────────────────────────────

class BiLSTM_ATT(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=150,
                 num_classes=2, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True,
                            bidirectional=True)
        self.attention = ScaledDotAttention(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)                    # (B, L, 2*H)
        ctx = self.attention(out)                  # (B, 2*H)
        return self.fc(self.dropout(ctx))


# ── BiGRU-ATT ────────────────────────────────────────────────────────────────

class BiGRU_ATT(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=150,
                 num_classes=2, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_size, batch_first=True,
                          bidirectional=True)
        self.attention = ScaledDotAttention(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.gru(emb)
        ctx = self.attention(out)
        return self.fc(self.dropout(ctx))


# ── RCNN ─────────────────────────────────────────────────────────────────────

class RCNN(nn.Module):
    """Recurrent CNN: BiLSTM + concat word emb + max-pool."""
    def __init__(self, vocab_size, embed_dim=300, hidden_size=150,
                 num_classes=2, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        # concat: left context + word emb + right context
        self.fc1 = nn.Linear(hidden_size * 2 + embed_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        emb = self.embedding(x)                     # (B, L, E)
        lstm_out, _ = self.lstm(emb)                # (B, L, 2*H)
        combined = torch.cat([lstm_out, emb], dim=-1)  # (B, L, 2*H+E)
        activated = torch.tanh(self.fc1(combined))  # (B, L, H)
        pooled = activated.max(dim=1)[0]            # (B, H)
        return self.fc2(self.dropout(pooled))
