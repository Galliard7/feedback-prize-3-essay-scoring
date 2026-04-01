# Feedback Prize 3 — Essay Scoring (Kaggle Competition)

![Competition Header](assets/header.png)

## Overview

The [Feedback Prize - English Language Learning](https://www.kaggle.com/competitions/feedback-prize-english-language-learning) competition (2022) challenged participants to predict 6 essay quality dimensions (cohesion, syntax, vocabulary, phraseology, grammar, conventions) for English Language Learner essays. Evaluated by MCRMSE (mean columnwise RMSE).

Kaggle profile: [illidan7](https://www.kaggle.com/illidan7)

## Approach

### 1. Classical NLP Baseline ("Poor Man's NLP")

Built an extensive handcrafted feature set: 50+ text statistics (letter/word/sentence/paragraph counts, complexity ratios), GloVe and FastText word embeddings, TextBlob sentiment analysis, and TF-IDF vectorization. Trained with LightGBM multi-output regression. This "PoorMan" component earned 34 upvotes and persisted all the way to the final ensemble.

### 2. Transformer Training (DeBERTa-v3-base)

Adopted the "Electro" architecture: DeBERTa-v3-base with WeightedLayerMeanPooling, LayerNorm, and layer-wise learning rate decay in TensorFlow. Iterated across token lengths (384, 512, 768, 1024). Also fine-tuned Funnel-Transformer-medium as an alternative architecture. 7-fold MultilabelStratifiedKFold CV throughout.

### 3. Pretrained Embedding Hill Climbing

The most creative approach: extracted frozen embeddings from 25+ transformer architectures (DeBERTa-v2-xxlarge, DeBERTa-v3-large, BART-large, FunnelTransformer, RoBERTa, DistilRoBERTa, Specter, LaBSE, sentiment models, GPT-2) and used hill climbing with RAPIDS SVR to find optimal combinations. The public submission notebook earned 73 upvotes — the best combination was DeBERTa-v3-large + DistilRoBERTa-base.

### 4. Pseudo-Labeling

Leveraged unlabeled Feedback Prize 1 texts (~15k additional essays), assigned pseudo-labels using trained DeBERTa models, then retrained to improve generalization.

### 5. Multi-Level Ensembling

Three complementary strategies: (1) prediction-level hill climbing for optimal model weights, (2) LGBM meta-learner stacking on OOF predictions with Optuna hyperparameter search, (3) final weighted ensemble combining DeBERTa variants, FunnelTransformer, embedding+SVR, and classical ML predictions.

## Results

| Model | CV MCRMSE | Notes |
|---|---|---|
| Classical NLP (LightGBM) | — | 50+ handcrafted features, GloVe/FastText |
| DeBERTa-v3-base (384 tokens) | — | Electro architecture, 7-fold CV |
| DeBERTa-v3-base (768 tokens) | — | Best single-model variant |
| Pretrained Embeddings + SVR | — | DeBERTa-v3-large + DistilRoBERTa (73 upvotes) |
| Funnel-Transformer-medium | — | Alternative architecture |
| DeBERTa + pseudo-labeling | — | Retrained with 15k FB Prize 1 essays |
| **Final Weighted Ensemble** | — | All components combined |

## Architecture

```mermaid
graph LR
    A["Student Essays"] --> B1["Classical NLP<br>50+ features<br>GloVe/FastText/TF-IDF"]
    A --> B2["DeBERTa-v3-base<br>384/512/768/1024 tokens"]
    A --> B3["Pretrained Embeddings<br>25+ transformers"]
    A --> B4["Funnel-Transformer"]
    B1 --> C1["LightGBM"]
    B2 --> C2["Fine-tuned Models"]
    B3 --> C3["RAPIDS SVR<br>Hill-Climb Selection"]
    B4 --> C4["Fine-tuned Model"]
    C1 --> D["Multi-Level Ensemble<br>Hill Climb + LGBM Stacker"]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E["6 Score Predictions"]
```

## Repository Structure

```
├── eda/
│   └── first-look-eda.ipynb                     # Text feature exploration + RF baseline
├── data-prep/
│   ├── create-stratified-folds.ipynb             # 7-fold MultilabelStratifiedKFold
│   └── create-pseudo-label-dataset.ipynb         # FB Prize 1 texts + pseudo-labels
├── feature-engineering/
│   ├── poorman-nlp.py                            # ★ Reusable feature library (5 votes)
│   ├── poorman-nlp-pipeline.ipynb                # ★ Full classical NLP pipeline (34 votes)
│   └── extract-pretrained-embeddings.ipynb       # Embeddings from 17+ transformers (11 votes)
├── training/
│   ├── bert-baseline.ipynb                       # First transformer attempt
│   ├── deberta-v3-base-training.ipynb            # Core DeBERTa training architecture
│   ├── deberta-v3-base-768.ipynb                 # Best single-model variant
│   ├── deberta-v3-pseudo-labeling.ipynb          # Pseudo-label retraining
│   └── funnel-transformer-finetune.ipynb         # Alternative architecture
├── ensemble/
│   ├── hill-climb-embeddings.ipynb               # ★ Embedding selection (16 votes)
│   ├── hill-climb-predictions.ipynb              # Prediction-level weight optimization
│   └── lgbm-stacker-training.ipynb               # LGBM meta-learner
└── inference/
    ├── pretrained-embeddings-submission.ipynb     # ★ Best embedding combo (73 votes)
    └── final-weighted-ensemble.ipynb              # Final ensemble: all components
```



## Kaggle Notebooks

Published notebooks on Kaggle ([illidan7](https://www.kaggle.com/illidan7)):

- [FB3 - Pretrained Embeddings Submission](https://www.kaggle.com/code/illidan7/fb3-pretrained-embeddings-submission) (73 upvotes)
- [Poor Man's NLP](https://www.kaggle.com/code/illidan7/poor-man-s-nlp) (34 upvotes)
- [FB3 - Hill Climb Pretrained Embeddings](https://www.kaggle.com/code/illidan7/fb3-hill-climb-pretrained-embeddings) (16 upvotes)
- [FB3 - Save Pretrained Embeddings](https://www.kaggle.com/code/illidan7/fb3-save-pretrained-embeddings) (11 upvotes)
- [PoorManNLP.py](https://www.kaggle.com/code/illidan7/poormannlp-py) (5 upvotes)

## Tech Stack

- **Classical NLP**: GloVe, FastText, TextBlob, TF-IDF, LightGBM/XGBoost/CatBoost
- **Transformers**: DeBERTa-v3-base/large, Funnel-Transformer, BERT, RoBERTa (TensorFlow)
- **Embeddings**: 25+ pretrained transformer architectures
- **Optimization**: Hill climbing, RAPIDS SVR (GPU), Optuna
- **Infrastructure**: Kaggle Notebooks (GPU/TPU), TensorFlow 2.x

## Competition

- **Name**: [Feedback Prize - English Language Learning](https://www.kaggle.com/competitions/feedback-prize-english-language-learning)
- **Type**: Multi-output regression (6 targets)
- **Metric**: MCRMSE (mean columnwise RMSE)
- **Timeline**: August — November 2022
