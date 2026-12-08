# A Hybrid GraphSAGE–Transformer Framework for Topology-Aware 5G Network Fault Classification and Explainable Recovery Recommendation

Hybrid GraphSAGE–Transformer framework for multi-class 5G-NIDD network anomaly classification, SHAP explainability, and rule-based recovery recommendations.

---

## Overview

This repository contains the end-to-end experimental notebook developed for a university thesis on 5G network anomaly classification. Using the public **5G-NIDD** dataset (`Combined.csv`, 1,215,890 traffic flow records across 9 classes), the pipeline combines relational feature-similarity modeling with sequential window modeling, benchmarks against classical and deep-learning baselines, and provides human-in-the-loop interpretability and recovery guidance.

### Core Pipeline Components
* **Graph Branch (`GraphSAGE`):** Builds a feature-similarity $k$-NN graph ($k=5$, Euclidean distance) over flow-window endpoints to learn relational neighborhood patterns.
* **Sequence Branch (`Transformer Encoder`):** Models intra-window patterns across ordered, non-overlapping 10-row traffic windows.
* **Fusion & Classification:** Concatenates GraphSAGE and Transformer embeddings into an MLP classifier for 9-class traffic classification (`Benign`, `UDPFlood`, `HTTPFlood`, `SlowrateDoS`, `TCPConnectScan`, `SYNScan`, `UDPScan`, `SYNFlood`, `ICMPFlood`).
* **Baseline & Ablation Benchmarks:** Compares the hybrid model against **Random Forest**, **XGBoost**, **LSTM**, **CNN-LSTM**, **Endpoint-MLP**, **GraphSAGE-only**, **Transformer-only**, and an unsupervised **Autoencoder** (binary anomaly reference).
* **Explainability & Recovery Advisory:** Applies **SHAP** for global/local feature attributions and maps predicted anomaly classes to deterministic, rule-based recovery recommendations.

---

## Dataset

This project uses the public **5G-NIDD (5G Network Intrusion Detection Dataset)** hosted on Fairdata:

* **Permanent Dataset Page (Recommended):** [Fairdata Etsin — 5G-NIDD Dataset](https://etsin.fairdata.fi/dataset/9d13ef28-2ca7-44b0-9950-225359afac65)
* **File Required:** Download and extract `Combined.zip` to obtain `Combined.csv`.
* **Note on `Encoded.csv`:** If present, `Encoded.csv` is inspected for schema reference only and is excluded from model training to prevent preprocessing leakage.

> **Important:** `Combined.csv` is not included in this repository due to GitHub file size limits. Place it in the `data/` folder (or upload it when prompted in Google Colab) and retain the SHA-256 checksum logged by the notebook.

---

## Methodological Scope & Integrity Controls

To ensure transparent and reproducible academic reporting, the experiment enforces the following boundaries:

* **Leakage Prevention:** Non-overlapping windows (`SEQUENCE_LENGTH = 10`, `SEQUENCE_STRIDE = 10`) are formed prior to the stratified `70 / 15 / 15` (train / validation / test) window-level split. All imputation, encoding, and scaling are fit strictly on the training split.
* **Graph Semantics:** The graph represents *feature-space similarity* rather than verified physical 5G radio/core topology.
* **Temporal Semantics:** When no verified wall-clock timestamp column is supplied, CSV row order is used strictly as a documented sequence proxy. Stratified window splits evaluate multi-class traffic classification rather than future-time forecasting.
* **Advisory Recovery Only:** Recovery outputs are offline recommendations for human review; no live network actions are executed.

---

## Quick Start

### Option 1: Google Colab (GPU Recommended)
1. Open the notebook (`5G_NIDD_Thesis_Execution_Notebook_v4_Execution_Status.ipynb`) in Google Colab.
2. Go to **Runtime → Change runtime type** and select a **T4 GPU**.
3. Upload `Combined.csv` when prompted (or place it in `/content/Combined.csv`).
4. Run **Runtime → Run all** in a fresh session.

### Option 2: Local Jupyter Environment
```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install required packages
pip install numpy pandas scikit-learn matplotlib seaborn torch xgboost shap joblib jupyter

# 3. Place Combined.csv inside data/ and launch Jupyter
jupyter notebook
