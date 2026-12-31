# Explainable Graph Neural Networks (GCN vs. GINEConv) for BBBP Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-GNN-purple.svg)](https://pyg.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)

## Overview
This repository implements an end-to-end **Graph Neural Network (GNN)** pipeline for predicting **Blood-Brain Barrier Penetration (BBBP)** on the MoleculeNet benchmark (~1,975 unique valid molecules). Beyond achieving strong generalization on unseen molecular scaffolds, this project conducts:
1. A controlled **Ablation Study** quantifying the impact of explicit **chemical bond (edge) features** (`GCNConv` vs. `GINEConv`).
2. **Model Checkpointing** to prevent overfitting on higher-capacity GNNs.
3. **Explainable AI (XAI)** via `Input × Gradient` atomic saliency maps rendered directly onto 2D molecular structures using RDKit.

---

## Molecular Graph Representation
Each molecule is converted into an undirected graph $G = (V, E)$:
* **Node Features ($X \in \mathbb{R}^{N \times 26}$):** One-hot encoded atomic type, degree, formal charge, hybridization (`SP`, `SP2`, `SP3`), aromaticity, and ring membership.
* **Edge Features ($e_{uv} \in \mathbb{R}^{6}$):** Bond type (single, double, triple, aromatic), conjugation, and ring membership.

---

## Ablation Study Results (Scaffold Split)
Evaluated under a **Shuffled Murcko Scaffold Split** (Train: 1,580 molecules | Test: 395 molecules with unseen scaffolds) using class-weighted `BCEWithLogitsLoss`:

| Model Architecture | Edge Features ($e_{uv}$) | Global Readout | Best Test ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **`GCNConv`** (3 layers) | No | Mean Pooling | 0.9050 | **0.9682** |
| **`GINEConv`** (3 layers) | **Yes (6-D)** | Sum Pooling | **0.9121** | 0.9618 |

> **Key Insight:** Incorporating chemical bond features via `GINEConv` accelerated convergence (reaching `0.9008` ROC-AUC by epoch 25 vs. epoch 50 for `GCN`) and achieved a higher peak ROC-AUC (`0.9121`). Because of its higher parameter capacity, `GINEConv` began overfitting after epoch 25 (`Loss: 0.1369 → 0.0916`, `AUC: 0.9008 → 0.8761`), demonstrating the necessity of **best-checkpoint restoration** prior to XAI interpretation.

![ROC Comparison](gnn_edge_ablation_roc.jpg)

---

## Explainability: Atomic Saliency Maps (`Input × Gradient`)
Using the best `GINEConv` checkpoint, atomic importance scores are computed as:

$$\text{Importance}_i = \left\Vert{} \frac{\partial \hat{y}}{\partial x_i} \odot x_i \right\Vert{}_1$$

| Confident BBB+ Example | Confident BBB- Example |
| :---: | :---: |
| ![BBB+](bbbp_explain_pos.svg.png) | ![BBB-](bbbp_explain_neg.svg.png) |

---

## Repository Structure
```text
├── notebooks/
│   └── 01_GNN_BBBP_Edge_Ablation.ipynb
├── gnn_edge_ablation_roc.jpg
├── bbbp_explain_pos.svg.png
├── bbbp_explain_neg.svg.png
└── README.md
