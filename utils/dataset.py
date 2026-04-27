"""
utils/dataset.py
PyTorch Dataset wrapper for Scam Sense.
"""

import torch
from torch.utils.data import Dataset
from utils.data_utils import preprocess_text, text_to_indices


class ScamDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=128):
        self.samples = []
        for text, label in zip(texts, labels):
            cleaned = preprocess_text(text)
            indices = text_to_indices(cleaned, vocab, max_len)
            self.samples.append((indices, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        indices, label = self.samples[idx]
        return (torch.tensor(indices, dtype=torch.long),
                torch.tensor(label, dtype=torch.long))
