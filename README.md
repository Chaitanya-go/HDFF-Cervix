# HDFF-Cervix: Automated Pap Smear Cell Classification System

**Pimpri Chinchwad College of Engineering & Research (PCCOER), Pune** — Group `BE_G21`  
**Team:** Chaitanya Joshi, Samarth Jagalpure, Shreyas Dalvi, Dishank More  
**Guide:** Prof. Trupti Lonkar  

---

## Overview

**HDFF-Cervix** is an automated Pap smear single-cell cervical cytology screening framework featuring a **live FastAPI + PyTorch clinical Web UI**, **Grad-CAM nuclear explainability**, optional **LAB-channel CLAHE** preprocessing, and a **Hybrid Deep Feature Fusion (HDFF)** architecture evaluated under leak-free stratified 5-fold cross-validation on **SIPaKMeD** (`5,015` / `4,049` crops across 5-Class, 3-Class triage, and 2-Class screening).

### Architecture Highlights
* **Custom Scratch Cytology Backbone (`IDCNN+CBAM`, 1.8M params):** Multi-scale parallel Inception dilated blocks (`1×1`, `3×3` with $r \in \{1, 2, 3\}$) + dual Channel & Spatial Attention (`CBAM`) trained strictly from zero on Pap cytology images (`512-D`).
* **Compact Transfer Learning Bank:** `MobileNetV2` (`1,280-D`), `DenseNet-121` (`1,024-D`), `ShuffleNetV2` (`1,024-D`), and `EfficientNet-B0` (`1,280-D`), plus Track D `EfficientNetV2-S` (`1,280-D`).
* **HDFF + PCA Compression (`5,120-D → PCA 95%`):** Concatenates multi-backbone features and removes collinear redundancy (`227–454-D`) before feeding **closed-form `Res-LSELM`** and **`FeatureBiLSTM`** classifiers.
* **Track D Swarm Selection (`BPSO`):** Binary Particle Swarm Optimization prunes `>72.6%` of `EfficientNetV2-S` features (`~350` retained), minimizing 3-Class Critical False Negatives to **`0.33%` (`7 / 2,099`)**.

---

## Validated 5-Fold Benchmarks (Zero Data Leakage)

| Clinical Tier | Champion Architecture | Raw → Compressed Dim | 5-Fold Mean Accuracy | Critical Safety / FN Metric |
| :--- | :--- | :---: | :---: | :--- |
| **5-Class Subtypes** | Custom IDCNN+CBAM + EfficientNet-B0 + BiLSTM | `1,792 → 101` (PCA) | **98.86%** | 34.9% error reduction vs solo baseline |
| **5-Class Grand ELM** | 5-Model Grand Fusion + Res-LSELM | `5,120 → 227` (PCA) | **98.66%** | Single-step closed-form solve (`<100 ms`) |
| **3-Class Clinical Triage** | 5-Model Grand Fusion + BiLSTM | `5,120 → 454` (PCA) | **98.36%** (±0.39%) | FN = **0.48%** (`10 / 2,099`) |
| **3-Class Track D (Safest)** | EfficientNetV2-S + BPSO | `1,280 → ~350` (BPSO) | **98.33%** (±0.45%) | FN = **0.33%** (`7 / 2,099` missed) |
| **2-Class Binary Screening** | 5-Model Grand Fusion + BiLSTM | `5,120 → 427` (PCA) | **98.46%** (±0.28%) | FN = **1.86%** (`39 / 2,099`), Spec `98.70%` |

*(Full 13-classifier leaderboards and fold breakdowns are documented in [results.md](results.md).)*

---

## Quick Start: Run the Live Screening Web UI Locally

All **11 Fold-1 UI `.pth` checkpoints**, precomputed Fold-1 HDFF heads (`app/artifacts/`), and **10 held-out Fold-1 sample cells** are included directly in this repository so you can run the UI immediately after cloning.

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Chaitanya-go/HDFF-Cervix.git
cd HDFF-Cervix
python -m venv .venv
```

Activate the virtual environment:
* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
* **Linux / macOS:** `source .venv/bin/activate`

Install packages:
```bash
pip install -r requirements.txt
```

### 2. Launch the Web UI Server
```bash
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser. Press `Ctrl + C` in the terminal to stop the server.

### 3. External Zero-Shot Sample Images (`external_test_samples/`)
Ready-to-test external Wikimedia Commons & unseen Danish Herlev cell images are included under `external_test_samples/` (try toggling **Apply CLAHE Preprocessing** on `02_Wikimedia_HPV_Koilocyte_Cell.jpg` to observe live nuclear contrast recovery and Grad-CAM focus).

---

## Repository Structure

```text
├── app/
│   ├── server.py               # FastAPI REST endpoints (/api/health, /api/samples, /api/predict, /api/benchmarks)
│   ├── model_engine.py         # PyTorch CNNs, IDCNN_CBAM, CLAHE, Res-LSELM, FeatureBiLSTM & Grad-CAM
│   ├── build_hdff_heads.py     # Offline Fold-1 PCA / Res-LSELM / BiLSTM artifact builder
│   ├── artifacts/              # Precomputed Fold-1 PCA + Res-LSELM + BiLSTM weights & sample manifest
│   └── static/index.html       # Self-contained 3-tab HTML/CSS/JS clinical screening interface
├── dataset_and_models/         # 11 UI Fold-1 .pth checkpoints, 5-fold split CSVs & 10 UI test cell crops
├── external_test_samples/      # External zero-shot validation images (Wikimedia & Herlev)
├── reports/                    # Confusion matrices & 9-strategy HDFF comparison bar charts
├── 02..20_*.ipynb              # Google Colab 5-fold training & HDFF/BPSO experiment notebooks
├── results.md                  # Master 5-fold benchmark tables & logs
├── project.md                  # Project planning & experimental design document
├── LICENSE                     # Proprietary copyright notice (All Rights Reserved)
└── requirements.txt            # Python environment dependencies
```

---

## License & Intellectual Property

**All Rights Reserved — Proprietary Academic & Research Software.**  
Copyright &copy; 2026 **Chaitanya Joshi, Samarth Jagalpure, Shreyas Dalvi, Dishank More &amp; Prof. Trupti Lonkar** (PCCOER, Pune).

* **Govt. of India Software Copyright:** Applied / Pending Registration — **Diary No. `SW-56537/2026-CO`** (`01 Dec 2026`).
* Public repository access is provided strictly for academic review and portfolio evaluation. Unauthorized copying, redistribution, or commercial use is prohibited without written permission (see [LICENSE](LICENSE)).
