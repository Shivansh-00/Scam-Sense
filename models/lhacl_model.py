"""
models/lhacl_model.py
LHACL: BiGRU/BiLSTM + Multi-Head Attention with Convolution (HAC) + Layer Norm.
Proposed architecture from "Scam Sense: NLP based call fraud detection system".

Architecture:
  Embedding → BiGRU/BiLSTM Encoder
            → HAC Module (Multi-Head Self-Attention + Multi-Scale Conv)
            → BiGRU/BiLSTM Decoder
            → Layer Normalization
            → Linear + Softmax
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ── HAC Module ───────────────────────────────────────────────────────────────

class HACModule(nn.Module):
    """Multi-Head Attention with Convolution (HAC).

    Combines:
      1. Position-wise FFN1
      2. Multi-Head Self-Attention (equation 7-10 in paper)
      3. Multi-scale convolution with max-pool (equations 12-14)
      4. Fusion FFN2 (equation 15)
    """

    def __init__(self, hidden_size: int, num_heads: int = 3,
                 kernel_sizes=(1, 2, 3, 4, 5), dropout: float = 0.1):
        super().__init__()
        d_model = hidden_size * 2          # bidirectional output dimension

        # FFN1  (eq. 5-6)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )

        # Multi-Head Attention  (eq. 7-10)
        self.mha = nn.MultiheadAttention(d_model, num_heads,
                                         dropout=dropout, batch_first=True)
        self.mha_norm = nn.LayerNorm(d_model)

        # Multi-scale convolution  (eq. 12-14)
        # Distribute filters evenly across kernel sizes
        num_k = len(kernel_sizes)
        filters_per_k = max(1, d_model // num_k)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, filters_per_k, k, padding=k // 2)
            for k in kernel_sizes
        ])
        conv_out_dim = filters_per_k * num_k

        # Project conv output back to d_model for fusion
        self.conv_proj = nn.Linear(conv_out_dim, d_model)

        # FFN2 with residual  (eq. 15)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn2_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H):
        # H: (B, L, d_model)

        # FFN1 + residual  (eq. 5-6)
        H_hat = H + self.ffn1(H)

        # Multi-Head Self-Attention  (eq. 7-10)
        ATT, _ = self.mha(H_hat, H_hat, H_hat)
        ATT_F = H_hat                              # eq. 11 ATT_F = H_hat

        # Multi-scale convolution  (eq. 12-14)
        M_tilde = ATT + ATT_F                      # eq. 11 residual
        x_conv = M_tilde.permute(0, 2, 1)         # (B, d_model, L)
        conv_outs = []
        for conv in self.convs:
            c = F.relu(conv(x_conv))              # (B, F, L')
            p = F.adaptive_max_pool1d(c, M_tilde.size(1))  # (B, F, L)
            conv_outs.append(p)
        T_C = torch.cat(conv_outs, dim=1).permute(0, 2, 1)  # (B, L, F*K)
        T_C = self.conv_proj(T_C)                 # (B, L, d_model)

        # T_CM = ATT ⊕ ATT_F  (already M_tilde)
        T_CM = M_tilde                             # eq. 15

        # FFN2  (eq. 15)
        fused = T_C + T_CM
        out = self.ffn2(fused)
        out = self.ffn2_norm(out + fused)          # residual + norm
        return self.dropout(out)


# ── Full LHACL model ─────────────────────────────────────────────────────────

class LHACL(nn.Module):
    """
    LHACL: BiGRU-based encoder-decoder with HAC module and layer normalization.

    Parameters
    ----------
    vocab_size   : vocabulary size
    embed_dim    : word embedding dimension (default 300, matching Word2Vec)
    hidden_size  : hidden size per direction of BiGRU/BiLSTM (default 150)
    num_heads    : attention heads (paper uses 3)
    kernel_sizes : convolution kernel widths (paper uses [1,2,3,4,5])
    num_classes  : 2 for binary fraud detection
    dropout      : dropout rate (paper uses 0.5)
    backbone     : 'gru' (default) or 'lstm'
    pad_idx      : padding index
    """

    def __init__(self, vocab_size: int, embed_dim: int = 300,
                 hidden_size: int = 150, num_heads: int = 3,
                 kernel_sizes=(1, 2, 3, 4, 5), num_classes: int = 2,
                 dropout: float = 0.5, backbone: str = "gru",
                 pad_idx: int = 0):
        super().__init__()
        d_model = hidden_size * 2

        # ① Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_drop = nn.Dropout(dropout)

        # ② Encoder (BiGRU or BiLSTM)
        self.backbone = backbone.lower()
        RNNClass = nn.GRU if self.backbone == "gru" else nn.LSTM
        self.encoder = RNNClass(embed_dim, hidden_size, batch_first=True,
                                bidirectional=True)

        # ③ HAC Module
        self.hac = HACModule(hidden_size, num_heads, kernel_sizes, dropout=0.1)

        # ④ Decoder (same RNN type, eq. 16-18)
        self.decoder = RNNClass(d_model, hidden_size, batch_first=True,
                                bidirectional=True)

        # ⑤ Layer Normalization (eq. 19-20)
        self.layer_norm = nn.LayerNorm(d_model)

        # ⑥ Linear projection + Softmax (eq. 21-22)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def _rnn_out(self, rnn, x):
        """Run RNN and return output sequence (handles both GRU and LSTM)."""
        if self.backbone == "gru":
            out, _ = rnn(x)
        else:
            out, (_, _) = rnn(x)
        return out   # (B, L, 2*H)

    def forward(self, x):
        # ① Embedding
        emb = self.embed_drop(self.embedding(x))    # (B, L, E)

        # ② Encode  (eq. 2-4)
        H = self._rnn_out(self.encoder, emb)         # (B, L, d_model)

        # ③ HAC  (eq. 5-15)
        M = self.hac(H)                              # (B, L, d_model)

        # ④ Decode  (eq. 16-18)
        H_prime = self._rnn_out(self.decoder, M)     # (B, L, d_model)

        # ⑤ Layer Norm  (eq. 19-20)
        H_norm = self.layer_norm(H_prime)

        # Global average pool over sequence → call-level vector  (eq. 21)
        O = H_norm.mean(dim=1)                       # (B, d_model)

        # ⑥ Classify  (eq. 22)
        logits = self.fc(self.dropout(O))            # (B, C)
        return logits
