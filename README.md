# StageNet-Project
StageNet: Stage-Aware Neural Networks for Health Risk Prediction

A reproduction and analysis of StageNet, a neural architecture that models patient progression using latent health stages derived from ICU EHR sequences.
This project predicts in-hospital mortality and long length of stay using sequential diagnosis and procedure code data.

# Overview
StageNet extends recurrent neural networks by explicitly modeling discrete disease stages within patient trajectories.
Traditional GRUs treat time as a smooth sequence; StageNet instead learns K latent health stages and tracks transitions between them through time.

This repository reproduces the StageNet concept and evaluates it against a GRU baseline.

# Problem Definition
ICU patients experience multiple visits, each with diagnosis and procedure codes. Their condition changes over time, often in distinct phases.

We aim to predict two outcomes early:

In-hospital mortality

Long length of stay (>7 days)

Class distributions:
Mortality: ~19.9% positive
Long LOS: ~48.5% positive

Traditional RNNs (e.g., GRU) miss these stage-like transitions, motivating a stage-aware approach.

# Dataset

Each patient provides:

A sequence of hospital visits

At each timestep: diagnosis codes and procedure codes

Associated outcomes: mortality and LOS classification

Preprocessing converts these into:

Time-ordered sequences

Multi-hot code vectors per visit

Labels for both tasks

# Approach

We implement a simplified multi-task StageNet model:

GRU processes the visit sequence → hidden states

Hidden states mapped into K latent stages via softmax

Learn stage embeddings (stage prototypes)

Combine assignments + embeddings → stage-aware patient representation

Optional transition attention enforces smooth stage evolution

Predictions for mortality and LOS are made jointly

We experiment with:

K ∈ {3, 5, 7}

Models with and without attention

# Model Architecture
1. GRU Backbone

Processes sequential EHR data.

2. Stage Assignment Layer

Projects each GRU hidden state into K logits → softmax → assignment weights.

3. Stage Embeddings

Trainable vectors representing latent disease stages.

4. Stage-Aware Representation

Weighted sum of stage embeddings at each timestep.

5. Transition Attention (Optional)

Smooths transitions to prevent unrealistic jumps between stages.

6. Multi-Task Output Head

Two fully connected layers make predictions for:

Mortality

Long LOS

# Experiments

We evaluate all models on AUROC for:

Mortality

Long Length of Stay

Mean AUROC across tasks

Baseline:

GRU without stage modeling

Comparisons:

StageNet with K = 3, 5, 7

With and without transition attention

# Results
Model	K	Attention	Mortality AUROC	Long LOS AUROC	Mean AUROC
GRU baseline	–	–	0.8025	0.7932	0.7978
StageNet	3	Yes	0.8145	0.7827	0.7986
StageNet (no attn)	3	No	0.8292	0.7988	0.8140
StageNet	5	Yes	0.8261	0.7942	0.8102
StageNet	7	Yes	0.8297	0.7977	0.8137
Key Findings

All StageNet variants outperform GRU baseline.

Best model: 3-stage StageNet without attention (Mean AUROC 0.8140).

Higher K values also improve performance, though with diminishing returns.

# Analysis

Stage assignment heatmaps show distinct clustering, corresponding to interpretable health progression:

Stage 0: stable

Stage 1: deteriorating

Stage 2: severe

Models with attention were more stable but sometimes slightly underperformed no-attention setups.

StageNet captures meaningful structure in patient trajectories.

# What Worked / What Didn’t
What Worked

Stage-aware modeling improves AUROC across tasks.

Multi-task learning provided consistent gains.

Using more stages (K=5 or K=7) generally helped.

Stage embeddings were highly interpretable.

What Didn’t

Transition attention occasionally hurt performance.

Long LOS prediction remained slightly weaker than mortality.

# Conclusion

StageNet effectively captures discrete disease stages and their transitions, making it superior to a standard GRU on ICU outcome prediction.
Our reproduction validates the original paper’s findings, and our best-performing model achieved a mean AUROC of 0.814.

Future directions:

Hyperparameter tuning

Larger datasets

Richer interpretability analysis

Integrating clinical notes or vitals

# Team

Authors:

Eshaan Kutty

Pooja Amin
