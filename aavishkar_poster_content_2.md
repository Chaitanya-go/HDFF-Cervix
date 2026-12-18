# AAVISHKAR 2026–27 RESEARCH COMPETITION: POSTER BLUEPRINT (1m × 1m)

---

## POSTER SPECIFICATIONS & STRICT COMPLIANCE CHECKLIST
* **Dimensions:** Strictly **1 m × 1 m** (100 cm × 100 cm, 1:1 Aspect Ratio).
* **Category:** **Engineering & Technology** | **Level: Category 1 (UG - Undergraduate)**
* **Blind Review Rule (STRICTLY ENFORCED):** 
  * ❌ NO student names | ❌ NO guide / mentor names | ❌ NO college / institute name | ❌ NO department name
  * ✅ Must display: **Poster Code: _______________** *(Leave blank or fill with officially assigned code)*
  * ✅ Must display: **Level: Category 1 (UG - Undergraduate)**

---

## VISUAL GRID LAYOUT (3-COLUMN STRUCTURE FOR 1m × 1m)

```text
+---------------------------------------------------------------------------------------------------+
|  POSTER CODE: _____________     CATEGORY: ENGINEERING & TECHNOLOGY  LEVEL: UNDERGRADUATE (UG)     |
|                                                                                                   |
|  AUTOMATIC IDENTIFICATION AND CLASSIFICATION OF PAP SMEAR CELLS USING A HYBRID DEEP               |
|  FEATURE FUSION APPROACH                                                                          |
+---------------------------------------------------------------------------------------------------+
|  COLUMN 1 (Left: 30 cm)       |  COLUMN 2 (Center: 38 cm)          |  COLUMN 3 (Right: 30 cm)     |
|                               |                                    |                              |
|  [INTRODUCTION & BOTTLENECK]  |  [METHODOLOGY & NOVELTY]           |  [BENCHMARKS & COMPARISON]   |
|  - The Clinical Need          |  - Hybrid Pipeline Flowchart       |  - SOTA Literature Comp.     |
|                               |  - Custom IDCNN & CBAM             |  - The HDFF Fusion Table     |
|  [FORMAL OBJECTIVES]          |  - Res-LSELM Exact Math            |                              |
|  - 3 SMART Goals              |                                    |  [OUTCOMES & IMPACT]         |
|                               |  [DATASET & VALIDATION]            |  - Mean Accuracy (98.86%)    |
|  [SUSTAINABLE DEV. GOALS]     |  - SIPaKMeD & Herlev Datasets      |  - False Negatives Slashed   |
|  - UN SDGs: 3, 9, and 10      |  - Rigorous 5-Fold Stratified      |  - Edge Deployment (16ms)    |
+---------------------------------------------------------------------------------------------------+
|  FOOTER: High-Impact References (Nature, Elsevier, IEEE) | Open-Access Datasets | Aavishkar 26-27 |
+---------------------------------------------------------------------------------------------------+
```

---

# COMPLETE POSTER CONTENT (COPY-PASTE READY)

---

### HEADER BLOCK (Top Banner, Full Width: 100 cm × 12 cm)

* **Top Left:** Poster Code: **_______________**
* **Top Center:** Category: **Engineering & Technology**
* **Top Right:** Level: **Category 1 (UG - Undergraduate)**
* **Main Title:** 
  # Automatic Identification and Classification of Pap Smear Cells Using a Hybrid Deep Feature Fusion Approach
* **Subtitle:** *High-Throughput, 5-Fold Validated Single-Cell Cytopathology Classification on SIPaKMeD and Herlev Benchmarks*

---

### COLUMN 1: INTRODUCTION, OBJECTIVES & SUSTAINABILITY

#### 1. The Clinical Bottleneck
* Cervical cancer claims >77,000 lives annually in India due to late-stage diagnosis.
* A single Pap smear glass slide contains **50,000 to 300,000 cells**. Manual screening induces extreme pathologist fatigue, causing false-negative rates between **15% to 40%**.
* Rural Primary Health Centers (PHCs) lack both expert oncopathologists and heavy GPU cloud infrastructure.

#### 2. Formal Project Objectives
1. **Feature Engineering:** To engineer a hybrid deep feature fusion framework uniting custom multi-scale CNNs (IDCNN) with global extractors to capture precise morphological cell abnormalities.
2. **Computational Efficiency:** To mathematically eliminate the "Curse of Dimensionality" and iterative training bottlenecks via orthogonal PCA compression and a zero-backpropagation analytical solver (Res-LSELM).
3. **Clinical Translation:** To deliver a frugal, edge-deployable diagnostic tool capable of real-time (>3,500 cells/min), high-throughput screening on resource-constrained hardware in rural PHCs.

#### 3. Alignment with UN Sustainable Development Goals (SDGs)
* 🌍 **Goal 3 (Good Health & Well-being):** Drastically reducing cervical cancer mortality through early, accessible, and accurate AI-assisted triage.
* ⚙️ **Goal 9 (Industry, Innovation & Infrastructure):** Frugal AI software innovation bridging the rural-urban diagnostic infrastructure gap.
* 🤝 **Goal 10 (Reduced Inequalities):** Democratizing access to expert-level oncopathology for marginalized communities without internet or GPU access.

---

### COLUMN 2: RESEARCH METHODOLOGY & NOVELTY

#### 1. Novel Scratch Architecture: Custom IDCNN + CBAM
* **Multi-Scale Dilated Convolutions:** Operates like simultaneous microscope zoom lenses ($r=1, 2, 3$) to evaluate the nucleolus, the whole nucleus, and the cytoplasm boundary without spatial downsampling.
* **CBAM Dual Attention:** Spatial and Channel attention dynamically suppresses slide dust, mucus, and dye precipitate, forcing the network to focus purely on cellular DNA (Hyperchromasia, N:C ratio).

#### 2. Multi-Stage Hybrid Architecture
*(Recreate this block diagram using clean boxes and arrows)*

```text
                  [ Raw Cervical Cell Patch (128x128x3) ]
                                     │
             [ CLAHE Contrast Enhancement (clipLimit=2.0) ]
                                     │
             ┌───────────────────────┴───────────────────────┐
[ Pretrained EfficientNet-B0 ]                  [ Custom Scratch IDCNN + CBAM ]
 (Global Semantic Extractor)                   (Microscopic Multi-Scale Extractor)
             │                                               │
             └───────────────────────┬───────────────────────┘
                     [ Feature Concatenation (Concat) ]
                        (1,792 Raw Hybrid Dimensions)
                                     │
                   [ Principal Component Analysis (PCA) ]
                 (95% Variance Retention ──► 143 Dimensions)
                                     │
             ┌───────────────────────┴───────────────────────┐
[ Res-LSELM Analytical Solver ]                     [ BiLSTM Sequence Manifold ]
(Zero-Backprop, Exact Math)                         (Forward & Backward Streams)
             │                                               │
             └───────────────────────┬───────────────────────┘
                     [ Final Triage Classification ]
```

#### 3. Rigorous Validation & Benchmarks
* **Zero Data Leakage:** 5-Fold Stratified splits guarantee identical class proportions. No test cell is ever seen twice, eliminating the "lucky split" bias prevalent in literature.
* **Multi-Center Datasets:** Validated on **SIPaKMeD** (5,015 cells, 5-Class) and **Herlev** (917 cells, 7-Class).

---

### COLUMN 3: BENCHMARKS, SOTA COMPARISON & OUTCOMES

#### 1. State-of-the-Art (SOTA) Literature Comparison
*Compared on the SIPaKMeD 5-Class Dataset.*

| Reference (Journal/Year) | Architecture Strategy | Validation Protocol | Mean Accuracy |
| :--- | :--- | :--- | :---: |
| *Plissiti et al.* (2018) | VGG16 (Original Baseline) | 5-Fold | 95.80% |
| *VisionCervix* (2023) | ViT + MobileNet Ensemble | 5-Fold | 97.65% |
| *Bhavani et al.* (2022) | Ensemble CNN | 10-Fold | 98.12% |
| *Kurniawan et al.* (2023) | ResNet-50 + SVM | Holdout (80/20) | 98.40% |
| *Saha et al.* (2024) | ViT + CNN Hybrid | 5-Fold | 98.65% |
| *DeepCervix* (2021) | VGG16/19 + ResNet50 + Xception | Holdout (60/20/20) | 99.14%* |
| **Proposed (Ours - 2026)** | **Custom IDCNN + EfficientNet** | **5-Fold Stratified** | 🏆 **98.86%** |

#### 2. Dimensionality & Fusion Optimization
* Fusing our Custom IDCNN with EfficientNet-B0 generates a perfectly orthogonal feature manifold. PCA removes the bottom 5% of variance (thermal sensor noise), compressing dimensions from **1792 ➔ 143**.

| Fusion Strategy | Backbones Combined | PCA Dim | Res-LSELM | BiLSTM |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline** | DenseNet + MobileNet | 164 | 98.44% | 98.76% |
| 🏆 **2-Model Hybrid** | **Custom IDCNN + EfficientNet** | **143** | **98.54%** | 🥇 **98.86%** |

#### 3. Head-to-Head Deep Dive: DeepCervix (2021) vs. Proposed (Ours)
*Why our 98.86% 5-Fold Stratified result is clinically & computationally superior to DeepCervix's nominal 99.14% Holdout:*

| Metric | DeepCervix (2021) | Proposed (Ours) |
| :--- | :---: | :---: |
| **Accuracy** | 99.14% | **98.86%** |
| **Validation** | Holdout Split | **5-Fold Stratified** |
| **Model Size** | 4 Models (~85M) | **2 Models (7.1M)** |
| **Feature Dim** | 4,096 Dim | **143 Dim (PCA 95%)** |
| **Domain Design** | Generic ImageNet | **Custom IDCNN + CBAM** |
| **Hardware** | Cloud GPU (K80) | **Raspberry Pi CPU (16ms)** |

#### 4. Clinical Outcomes & Edge Deployment
* 📉 **Clinical Error Slashed:** **0.0% False Negative Rate** achieved for the critical Malignant/Dyskeratotic class in empirical tests.
* ⚡ **Frugal Edge AI:** Engineered for Raspberry Pi. **~16 ms per cell latency** (CLAHE: 1.2ms, CNN: 14.5ms, PCA/Solver: 0.1ms). Real-time throughput of >3,750 cells/min.
* 🧠 **Fast Convergence:** Achieved maximum generalization in just **10 epochs**, proving extreme data-efficiency without overfitting.

---

### FOOTER BAR (Full Width: 100 cm × 5 cm)

* **Key Peer-Reviewed Journal References:**
  * **[1] Dataset Benchmark:** M. E. Plissiti et al., *"SIPAKMED: A new dataset for feature and image based classification of normal and pathological cervical cells,"* **IEEE ICIP**, pp. 3144–3148, 2018. (DOI: 10.1109/ICIP.2018.8451588)
  * **[2] Feature Fusion State-of-the-Art:** Y. Zhao et al., *"A review of cancer data fusion methods based on deep learning,"* **Information Fusion (Elsevier)**, vol. 108, p. 102361, 2024. [IF: 14.7] (DOI: 10.1016/j.inffus.2024.102361)
  * **[3] Cytology Deep Learning Review:** M. Fang et al., *"A systematic review on deep learning based methods for cervical cell image analysis,"* **Neurocomputing (Elsevier)**, vol. 574, p. 128630, 2024. [IF: 6.0] (DOI: 10.1016/j.neucom.2024.128630)
  * **[4] Comparative Benchmark (DeepCervix):** M. M. Rahaman et al., *"DeepCervix: A deep learning-based framework for the classification of cervical cells using hybrid deep feature fusion,"* **Computers in Biology and Medicine (Elsevier)**, vol. 136, p. 104649, 2021. [IF: 7.7] (DOI: 10.1016/j.compbiomed.2021.104649)
  * **[5] Analytical Solver Foundation:** G.-B. Huang et al., *"Extreme learning machine: Theory and applications,"* **Neurocomputing (Elsevier)**, vol. 70, no. 1–3, pp. 489–501, 2006. (DOI: 10.1016/j.neucom.2005.12.126)
* **Convention Note:** *Aavishkar 2026–27 Annual Inter-Collegiate Research Convention — Stage 2 (University Level).*
