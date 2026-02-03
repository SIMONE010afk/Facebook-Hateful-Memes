# Facebook Hateful Memes - Multimodal Hate Speech Detection

A technical deep-learning project for **binary hateful meme classification** using the [Facebook Hateful Memes](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset) dataset.

The work explores three modeling tracks:
- **Text-only** baselines (LSTM and TF-IDF + Logistic Regression)
- **Image-only** classification (VGG16 feature extraction + MLP)
- **Multimodal fusion** (text + visual features)

---

## 1) Project Objective

Hateful memes are intrinsically **multimodal**: semantic meaning often emerges from the interaction between text and image content.  
This project evaluates whether combining text and visual features improves detection quality compared to unimodal models.

---

## 2) Dataset

- **Source**: `parthplc/facebook-hateful-meme-dataset` (Kaggle)
- **Loaded file**: `train.jsonl`
- **Samples**: **8,500**
- **Schema**:
  - `id` (int)
  - `img` (image relative path)
  - `label` (0 = non-hateful, 1 = hateful)
  - `text` (OCR/transcribed meme text)

### Label distribution

| Label | Meaning       | Count | Percentage |
|------:|---------------|------:|-----------:|
| 0     | Non-hateful   | 5,450 | 64.12%     |
| 1     | Hateful       | 3,050 | 35.88%     |

### Text length statistics (characters)

| Label | Mean | Std | Min | 25% | 50% | 75% | Max |
|------:|-----:|----:|----:|----:|----:|----:|----:|
| 0     | 58.49 | 35.11 | 4 | 35 | 51 | 72 | 433 |
| 1     | 68.48 | 39.45 | 4 | 40 | 61 | 88 | 406 |

---

## 3) Data Pipeline

### 3.1 Text preprocessing

- Lowercasing
- Punctuation removal
- Custom stop-word filtering
- Creation of `filtered_text` column used for downstream text modeling

### 3.2 Split strategy

Stratified split with fixed seed (`random_state=42`):
- **Train**: 5,950 samples (70%)
- **Validation**: 1,275 samples (15%)
- **Test**: 1,275 samples (15%)

### 3.3 Image preprocessing

- Pretrained **VGG16** (`include_top=False`, ImageNet weights)
- `GlobalAveragePooling2D` to obtain compact image descriptors
- Output visual embedding size: **512 features/image**
- Standardization via `StandardScaler`

Saved artifact:
- `/content/features_vgg16_full_dataset.npz`

---

## 4) Modeling Approaches

### 4.1 Text-only model A: BiLSTM (simplified)

Configuration:
- Tokenizer vocabulary: `max_features=8000`
- Sequence length: `max_len=100`
- Embedding: 128
- Core: `Bidirectional(LSTM(64, dropout=0.3))`
- Dense head with dropout regularization
- Loss: binary cross-entropy
- Optimizer: Adam (`lr=1e-3`)
- Early stopping on validation loss

### 4.2 Text-only model B: TF-IDF + Logistic Regression

Configuration:
- TF-IDF `max_features=10000`
- N-grams: `(1,2)`
- `min_df=2`
- Logistic Regression: `class_weight='balanced'`, `max_iter=500`

### 4.3 Image-only model

Configuration:
- Input: 512-D VGG16 features
- MLP head: `256 -> 128 -> 64 -> 1` with dropout
- Loss: binary cross-entropy
- Metrics: accuracy, precision, recall, F1 (post-hoc)

### 4.4 Multimodal model (text + image)

Architecture:
- **Text branch**: Embedding + SpatialDropout + BiLSTM
- **Image branch**: Dense layers over VGG16 pooled features
- **Fusion**: concatenation of text and image latent representations
- **Classifier head**: dense stack with dropout
- Output: sigmoid (binary classification)

Training setup:
- Epochs: up to 20
- Batch size: 32
- Optimizer: Adam (`lr=1e-3`)
- Callbacks: EarlyStopping + ReduceLROnPlateau
- Early stopping triggered at epoch 7, best weights restored from epoch 2

---

## 5) Results (Test Set)

### 5.1 Text-only comparison

| Model | Accuracy | Precision | Recall | F1 |
|------|---------:|----------:|-------:|---:|
| BiLSTM (simplified) | **0.6886** | **0.6048** | 0.3843 | - |
| TF-IDF + Logistic Regression | 0.6439 | 0.5038 | **0.5852** | **0.5414** |

### 5.2 Image-only vs Multimodal

| Model | Accuracy | F1 |
|------|---------:|---:|
| Image-only (VGG16 features + MLP) | 0.5796 | 0.4018 |
| **Multimodal (Text + Image)** | **0.6847** | **0.5180** |

### 5.3 Multimodal classification report (test)

| Class | Precision | Recall | F1 | Support |
|------|----------:|-------:|---:|--------:|
| Non Hateful | 0.73 | 0.80 | 0.77 | 817 |
| Hateful | 0.57 | 0.47 | 0.52 | 458 |

Key takeaway: adding textual information to visual features significantly improves the hateful-meme detection signal over image-only modeling.

---

## 6) Technical Discussion

- The dataset is **moderately imbalanced** (approx. 64/36), which affects precision/recall trade-offs.
- Text-only models show complementary behavior:
  - BiLSTM: higher precision, lower recall for hateful class.
  - TF-IDF + LR: more balanced retrieval (higher recall/F1).
- The multimodal model outperforms image-only by a large margin, confirming that hateful meme semantics are not purely visual.
- Training logs indicate early overfitting in deeper configurations; regularization and early stopping are essential.

---

## 7) Reproducibility Notes

This workflow was developed in Google Colab and uses Kaggle download APIs.

Main dependencies used in the notebook:
- TensorFlow / Keras
- scikit-learn
- pandas, numpy
- matplotlib, seaborn, wordcloud
- nltk
- torchvision / torch (imported)
- transformers (imported)

Minimal reproducible steps:

```bash
# 1) Configure Kaggle API key in ~/.kaggle/kaggle.json
# 2) Download dataset
kaggle datasets download parthplc/facebook-hateful-meme-dataset -p /content/input_data/facebook-hateful-Memes

# 3) Unzip dataset
unzip /content/input_data/facebook-hateful-Memes/facebook-hateful-meme-dataset.zip -d /content/input_data/facebook-hateful-Memes

# 4) Run notebook cells in order
```

---

## 8) Limitations and Next Steps

Current limitations:
- Evaluation performed on `train.jsonl` split (not blind competition split)
- Binary setup only; no interpretability module
- No threshold calibration / cost-sensitive decision policy

Suggested extensions:
1. Replace VGG16 features with CLIP/ViT multimodal embeddings.
2. Add class-weighted or focal loss for harder hateful examples.
3. Calibrate decision threshold using validation PR curves.
4. Add explainability (Grad-CAM for image branch + attention/saliency for text branch).
5. Benchmark with stronger text encoders (e.g., RoBERTa) in late-fusion architecture.

---

## 9) Repository Contents

- `Facebook_Hateful_Memes.ipynb`: complete exploratory + modeling workflow
- `README.md`: project technical documentation

---

## 10) Author Notes

The notebook includes iterative experimentation (model simplification, diagnostics, and branch-level ablations) to justify the final multimodal direction based on measured test behavior rather than assumptions.
