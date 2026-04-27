# Scam Sense — NLP-Based Call Fraud Detection System

Full implementation of the LHACL architecture and baselines from:

> **"Scam Sense: NLP based call fraud detection system"**  
> Aryan, Rohit N Rajput, Gopirajan P V  
> SRM Institute of Science and Technology

---

## Project Structure

```
scam_sense/
├── models/
│   ├── cnn_model.py       # TextCNN baseline
│   ├── rnn_models.py      # BiLSTM, BiGRU, BiLSTM-ATT, BiGRU-ATT, RCNN
│   └── lhacl_model.py     # Proposed LHACL model (HAC module)
├── utils/
│   ├── data_utils.py      # Data generation, preprocessing, vocab, splits
│   ├── dataset.py         # PyTorch Dataset wrapper
│   └── metrics.py         # Accuracy, Precision, Recall, F1
├── train_all.py           # Train ALL models and compare
├── predict.py             # Single-call inference script
├── trainer.py             # Generic training engine
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quickstart

### 1. Train all models (full run)

```bash
python train_all.py --epochs 10
```

### 2. Quick smoke test (3 epochs, small data)

```bash
python train_all.py --quick
```

### 3. Single call prediction

```bash
python predict.py "Hello, your account is compromised. Share OTP immediately."
```

### 4. Interactive mode

```bash
python predict.py --interactive
```

---

## Models

| Model       | Description |
|-------------|-------------|
| CNN         | TextCNN with kernel sizes [1,2,3,4,5] |
| BiLSTM      | Bidirectional LSTM |
| BiGRU       | Bidirectional GRU |
| BiLSTM-ATT  | BiLSTM + additive attention |
| BiGRU-ATT   | BiGRU + additive attention |
| RCNN        | Recurrent CNN (BiLSTM + word emb + max-pool) |
| **LHACL**   | **Proposed: BiGRU + HAC module + LayerNorm** |

---

## LHACL Architecture

```
Input Transcript
      ↓
  Embedding (Word2Vec-style, dim=300)
      ↓
  BiGRU Encoder  (hidden=150 → output dim=300)
      ↓
  ┌─────────────────────────────────────────────┐
  │  HAC Module                                 │
  │  ① FFN1 + residual                          │
  │  ② Multi-Head Self-Attention (3 heads)      │
  │  ③ Multi-Scale Convolution [1,2,3,4,5]     │
  │  ④ FFN2 + residual                          │
  └─────────────────────────────────────────────┘
      ↓
  BiGRU Decoder
      ↓
  Layer Normalization
      ↓
  Global Average Pool → Linear → Softmax
      ↓
  Fraud / Normal
```

---

## Hyperparameters (from paper)

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Batch Size | 128 |
| Embedding Dim | 300 |
| Dropout | 0.5 |
| BiGRU Hidden Size | 150 |
| Attention Heads | 3 |
| Kernel Sizes | [1,2,3,4,5] |

---

## Output Files

After training:
- `results/metrics.json` — Test metrics for all models
- `results/history.pkl` — Training history (loss, acc, f1 per epoch)
- `results/vocab.pkl` — Vocabulary dictionary
- `results/training_curves.png` — Validation accuracy/F1 curves
- `results/lhacl_confusion_matrix.png` — LHACL confusion matrix
- `saved_models/*.pt` — Saved model weights

---

## Results (expected, from paper)

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| CNN | 0.8933 | 0.8935 |
| BiLSTM | 0.8805 | 0.8808 |
| BiGRU | 0.8885 | 0.8884 |
| BiLSTM-ATT | 0.8926 | 0.8923 |
| BiGRU-ATT | 0.8976 | 0.8972 |
| RCNN | 0.8931 | 0.8934 |
| **LHACL** | **0.9153** | **0.9153** |

---

## Citation

```
Aryan, Rohit N Rajput, Gopirajan P V.
"Scam Sense: NLP based call fraud detection system."
SRM Institute of Science and Technology, Chennai, Tamil Nadu, India.
```
