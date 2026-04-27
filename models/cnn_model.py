"""
models/cnn_model.py
TextCNN baseline — multichannel with kernel sizes [1,2,3,4,5].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, num_filters=150,
                 kernel_sizes=(1, 2, 3, 4, 5), num_classes=2,
                 dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (B, L)
        emb = self.embedding(x).permute(0, 2, 1)          # (B, E, L)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))                          # (B, F, L-k+1)
            p = F.adaptive_max_pool1d(c, 1).squeeze(2)    # (B, F)
            pooled.append(p)
        out = torch.cat(pooled, dim=1)                     # (B, F*K)
        out = self.dropout(out)
        return self.fc(out)                                # (B, C)
