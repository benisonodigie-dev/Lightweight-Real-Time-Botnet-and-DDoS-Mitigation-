# Lightweight Real-Time Botnet and DDoS Mitigation at the Network Edge Using Quantised Deep Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2.2](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime 1.17.1](https://img.shields.io/badge/ONNX_Runtime-1.17.1-005CED.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Dataset: CICIoT2023](https://img.shields.io/badge/Dataset-CICIoT2023-0F766E.svg)](https://www.unb.ca/cic/datasets/iotdataset-2023.html)

Official reference implementation of the two-stage spatio-temporal intrusion detection compression and real-time edge mitigation framework presented in:

> **Lightweight Real-Time Botnet and DDoS Mitigation at the Network Edge Using Quantised Deep Learning**  
> Benison Blessing Odigie, Olorunfemi Paul Bernard, and Surajudeen Adegoke  
> *Department of Data Science / Department of Cyber Security / Department of Information Technology, University of Benin, Benin City, Nigeria*

---

## Table of Contents
1. [Overview & Two-Stage Architecture](#1-overview--two-stage-architecture)
2. [Key Empirical Highlights](#2-key-empirical-highlights)
3. [Repository Structure](#3-repository-structure)
4. [Installation & Environment Setup](#4-installation--environment-setup)
5. [Dataset Preparation (CICIoT2023)](#5-dataset-preparation-ciciot2023)
6. [Quickstart Execution](#6-quickstart-execution)
7. [Module Breakdown](#7-module-breakdown)
8. [Automated Tables & Figures Generation](#8-automated-tables--figures-generation)
9. [Citation & License](#9-citation--license)

---

## 1. Overview & Two-Stage Architecture

Deploying hybrid convolutional-recurrent neural networks (`1D-CNN/LSTM`) on resource-constrained IoT edge gateways requires overcoming floating-point multiply–accumulate (MAC) bottlenecks, SRAM constraints, and severe class imbalance (where volumetric DDoS/DoS floods exceed 90% of CICIoT2023 traffic while Web and Brute-Force attacks account for $<0.2\%$).

This repository implements an end-to-end **two-stage pipeline**:

* **Stage I — Offline Class-Weighted Knowledge Distillation & Hybrid INT8 Post-Training Quantisation (PTQ):**
  1. **Leak-Free Preprocessing:** Purges non-finite/duplicate rows, groups traffic into contiguous, non-overlapping `/24` subnet capture sessions before stratified `70% / 15% / 15%` splitting, fits min–max scaling bounds ($[0, 1]$) strictly on $\mathcal{D}_{\text{train}}$, and constructs intra-split sliding windows $\mathbf{X}_t \in \mathbb{R}^{W \times D}$ ($W = 10, D = 46$).
  2. **Class-Weighted Response Distillation:** Compresses a high-capacity FP32 `1D-CNN + BiLSTM` teacher ($M_T$, 546,312 params) into a compact `1D-CNN + Unidirectional LSTM` student ($M_S$, 24,712 params) using temperature-scaled KL divergence ($\tau = 4.0, \alpha = 0.7$) paired with inverse-frequency class weights $w_c = N / (C \cdot N_c)$.
  3. **Hybrid INT8 ONNX Export:** Folds BatchNorm parameters into Conv1D layers, applies static per-channel symmetric INT8 weight quantisation + statically calibrated asymmetric activation quantisation (`QLinearConv` / `QLinearMatMul`) over a stratified calibration set ($|\mathcal{D}_{\text{cal}}| = 1,000$), and applies dynamic per-tensor activation quantisation (`DynamicQuantizeLSTM`) to preserve recurrent gating precision.

* **Stage II — Online Single-Batch Edge Gateway Inference & Mitigation:**
  1. Maintains per-`/24` subnet sliding ring buffers ($\mathcal{B}_{\text{subnet}}$) and an active inline blocklist ($\mathcal{L}_{\text{block}}$).
  2. Executes single-threaded streaming inference (`batch_size = 1`) via ONNX Runtime against a deterministic **$1.0\text{ ms}$ edge SLA**.
  3. Enforces automated mitigation policies: immediate inline packet dropping for high-confidence attack detections ($\hat{y} \neq \text{Benign}, p_{\max} \ge \tau_{\text{conf}}$) or subnet rate-limiting with low-confidence SOAR alerting ($\hat{y} \neq \text{Benign}, p_{\max} < \tau_{\text{conf}}$).

---

## 2. Key Empirical Highlights

| Metric / System Property | Teacher $M_T$ (FP32, 8-Cls) | Proposed Student $M_S$ (INT8, 8-Cls) | Improvement / Status |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | 546,312 | 24,712 | **$22.1\times$ reduction** |
| **Exact Arithmetic MACs / Window** | 3,159,552 | 168,320 | **$18.77\times$ reduction** |
| **Serialised ONNX Model Size** | 2,143.3 KB | 61.1 KB (~24.7 KB raw INT8 weights) | **$35.1\times$ reduction** |
| **Peak Runtime Activation RAM** | 124.8 KB | 18.4 KB | Fits sub-256 KB MCU SRAM |
| **Single-Thread Latency ($p_{50}$ / $p_{99}$)** | 0.817 ms / 1.196 ms | **0.312 ms / 0.384 ms** (ONNX RT) | **$3.11\times$ tail speedup** (Passes $<1.0\text{ ms}$ SLA) |
| **Sustained Single-Core Throughput** | 1,196.0 flows/s | **3,184.7 flows/s** | **$2.66\times$ throughput gain** |
| **8-Class Imbalanced Gorodkin MCC** | $0.9891 \pm 0.0009$ | **$0.9817 \pm 0.0014$** | Within 0.0074 of FP32 Teacher |
| **8-Class Balanced-Shift MCC** | $0.9091 \pm 0.0082$ | **$0.8746 \pm 0.0110$** | **+0.2110** vs. Unweighted INT8 PTQ ($0.6636$) |
| **34-Class Imbalanced Gorodkin MCC** | $0.9791 \pm 0.0013$ | **$0.9684 \pm 0.0019$** | Scales cleanly to 34 fine-grained classes |

---

## 3. Repository Structure

```text
edge_ids/
├── models.py                   # Teacher1DCNNLSTM & Student1DCNNLSTM + BatchNorm folding & exact MAC counter
├── data_pipeline.py            # Sanitisation, contiguous /24 session stratified split, & sliding windows (W=10, D=46)
├── train_distill_quantize.py   # Stage I: Teacher training, class-weighted KD loss, & hybrid INT8 ONNX export
├── evaluate_and_mitigate.py    # Stage II: Gorodkin MCC, Balanced-Shift eval, latency profiler, & EdgeGatewayMitigator
├── charts_and_tables.py        # Automated generator for Tables III–V (CSV/MD/TEX) & Figures 2–3 (300 DPI PNG)
├── run_pipeline.py             # End-to-end CLI driver orchestrating Stage I, Stage II, and artifact export
└── outputs/                    # Auto-generated models, benchmark tables, and 300 DPI plots
    ├── tables/
    └── figures/
```

---

## 4. Installation & Environment Setup

Create an isolated Python virtual environment and install the pinned software stack used for deterministic single-thread CPU benchmarking:

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

pip install --upgrade pip
pip install torch==2.2.2 onnx==1.16.0 onnxruntime==1.17.1 numpy pandas scikit-learn matplotlib==3.8.4 tabulate
```

> **Note on CPU Thread Pinning:** To replicate deterministic single-core edge gateway execution, `evaluate_and_mitigate.py` explicitly configures `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, and `ORT_SEQUENTIAL` mode in ONNX Runtime.

---

## 5. Dataset Preparation (CICIoT2023)

1. Download the **CICIoT2023** CSV flow records from the official Canadian Institute for Cybersecurity (University of New Brunswick) repository:  
   `https://www.unb.ca/cic/datasets/iotdataset-2023.html`
2. Place the extracted CSV files into a dedicated directory (e.g., `./data/CICIoT2023_CSVs/`).
3. Each CSV must contain the $D = 46$ numerical statistical/header features and the target `label` column (plus optional `subnet_24_pair` metadata; if omitted, `data_pipeline.py` automatically reconstructs contiguous capture session blocks to prevent boundary leakage).
4. Both **8-class macro taxonomy** (`Benign`, `DDoS`, `DoS`, `Mirai`, `Spoofing`, `Recon`, `Web`, `BruteForce`) and **34-class fine-grained taxonomy** mappings are built directly into `data_pipeline.py`.

---

## 6. Quickstart Execution

### Run the 8-Class Macro Taxonomy Pipeline
Trains the FP32 teacher, distils the class-weighted student ($\tau = 4.0, \alpha = 0.7$), exports the hybrid INT8 ONNX model, runs single-thread $N=10,000$ latency profiling, computes Gorodkin MCC, and demonstrates inline gateway mitigation:

```bash
python run_pipeline.py \
  --csv_dir ./data/CICIoT2023_CSVs \
  --taxonomy 8class \
  --epochs 30 \
  --seed 42
```

### Run the 34-Class Fine-Grained Taxonomy Pipeline
```bash
python run_pipeline.py \
  --csv_dir ./data/CICIoT2023_CSVs \
  --taxonomy 34class \
  --epochs 30 \
  --seed 42
```

### Verify Architectural Parameter Counts & Theoretical MACs
```bash
python models.py
```

---

## 7. Module Breakdown

* **`models.py`**:
  * `Teacher1DCNNLSTM`: Two padded `Conv1d` blocks (`128 -> 256`, $K=3$), `MaxPool1d(2)`, `BiLSTM(128 units/dir)`, and `Dense(256 -> 128 -> C)` with `Dropout(0.3)`.
  * `Student1DCNNLSTM`: Two padded `Conv1d` blocks (`32 -> 64`, $K=3$), `MaxPool1d(2)`, unidirectional `LSTM(32 units)`, and `Dense(32 -> 32 -> C)`, exposing `.fold_batchnorm()` via `torch.ao.quantization.fuse_modules`.
  * `compute_exact_macs()`: Evaluates exact per-window MAC complexity analytically.

* **`data_pipeline.py`**:
  * `sanitize_and_deduplicate()`: Removes `NaN`, `±Inf`, and duplicate flow rows.
  * `contiguous_session_stratified_split()`: Assigns entire contiguous `/24` subnet capture sessions into disjoint `70/15/15` splits so sliding windows never cross train/test boundaries.
  * `build_sliding_windows()`: Applies train-only min–max scaling ($\epsilon = 10^{-8}$) and generates sequences of shape `(N, 10, 46)`.

* **`train_distill_quantize.py`**:
  * `class_weighted_kd_loss()`: Implements $\mathcal{L}_{\text{total}}(\theta_S) = (1 - \alpha)\mathcal{L}_{\text{WCE}}(y, p_S(1)) + \alpha \tau^2 D_{\text{KL}}(p_T(\tau) \parallel p_S(\tau))$.
  * `export_hybrid_int8_onnx()`: Combines `quantize_static` (`QOperator`, per-channel `QInt8` weights, stratified $|\mathcal{D}_{\text{cal}}|=1,000$ activation calibration on `Conv`, `Gemm`, `MatMul`) with `quantize_dynamic` (`DynamicQuantizeLSTM`) and validates the resulting graph via `onnx.checker`.

* **`evaluate_and_mitigate.py`**:
  * `compute_gorodkin_mcc()`: Exact $C$-class Gorodkin Matthews correlation coefficient implementation.
  * `evaluate_onnx_multiclass()`: Evaluates both natural holdout prevalence and class-balanced distribution-shift splits (`2,500` windows/class).
  * `benchmark_single_thread_latency()`: Measures $p_{50}, p_{95}, p_{99}$, mean $\pm$ std latency, sustained throughput (`flows/s`), and `< 1.0 ms` SLA pass/fail over $N = 10,000$ streaming windows after $1,000$ warm-up passes.
  * `EdgeGatewayMitigator`: Stateful per-`/24` subnet ring buffer and inline blocklist controller (`process_flow()`).

---

## 8. Automated Tables & Figures Generation

Use `charts_and_tables.py` to convert experimental run logs into publication-ready tables and 300 DPI figures:

* **Tables (`outputs/tables/`):** Exports **Table III** (parameters, MACs, serialised storage, peak activation RAM), **Table IV** (single-thread $p_{50}/p_{95}/p_{99}$ latencies, throughput, SLA status), and **Table V** (accuracy, Weighted-F1, Macro-F1, Imbalanced MCC, Balanced-Shift MCC, minority class F1) simultaneously in `.csv`, `.md`, and `.tex` formats.
* **Figures (`outputs/figures/`):**
  * `fig2_benchmarks.png` (**300 DPI**): Dual-panel summary comparing single-thread latency percentiles against the $1.0\text{ ms}$ SLA alongside Gorodkin MCC & Macro-F1 across compression ablations.
  * `fig3_footprint_scaling.png` (**300 DPI**): Log-scale comparison of serialised ONNX storage vs. peak runtime activation SRAM relative to a `256 KB` microcontroller SRAM budget.

---

## 9. Citation & License

If you use this codebase or experimental protocol in your research, please cite:

```bibtex
@article{odigie2026lightweight,
  title   = {Lightweight Real-Time Botnet and DDoS Mitigation at the Network Edge Using Quantised Deep Learning},
  author  = {Odigie, Benison Blessing and Bernard, Olorunfemi Paul and Adegoke, Surajudeen},
  year    = {2026},
  note    = {University of Benin, Benin City, Nigeria}
}
```

This project is released for academic and non-commercial research use. Please adhere to the Canadian Institute for Cybersecurity (UNB) terms of use when downloading and distributing derived artifacts from the CICIoT2023 dataset.