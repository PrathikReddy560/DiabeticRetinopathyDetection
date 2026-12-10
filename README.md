# RetinaAI — Edge-Deployable Autonomous Diabetic Retinopathy Screening System

[![Platform](https://img.shields.io/badge/Hardware-Raspberry%20Pi%204%20%2F%205-red.svg)](https://www.raspberrypi.com/)
[![Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20%2B%20NumPy-blue.svg)](https://onnxruntime.ai/)
[![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-emerald.svg)]()
[![Uncertainty](https://img.shields.io/badge/Uncertainty-VBLL%20%28Bayesian%29-amber.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, ultra-low-cost (**₹10,390 / ~$125**), point-of-care **Diabetic Retinopathy (DR) screening system** designed for resource-constrained clinical settings. The system couples a low-cost ophthalmic lens apparatus with a cascaded two-stage deep learning pipeline executing on a **Raspberry Pi** in **under 200 ms per image** without cloud connectivity or GPU acceleration.

---

## Key Innovations & Software Highlights

1. **Two-Stage Cascaded Edge Architecture**:
   - **Stage 1 (GANomaly Gate)**: One-class anomaly detection gate that screens healthy fundus images in **~30 ms**.
   - **Stage 2 (VBLL Severity Grader)**: EfficientNet-B0 + Variational Bayesian Last Layer (VBLL) grading DR severity across 5 classes (0–4).
2. **Epistemic Uncertainty Quantification & Rejection Gate**:
   - Uses **30 posterior weight samples** drawn from the learned Gaussian weight distribution $q(W) \sim \mathcal{N}(\mu_W, \sigma^2_W)$.
   - Computes Maximum Softmax Probability (MSP), predictive entropy, top-2 margin, and posterior standard deviation (`std > 0.15` triggers **"Refer for Manual Review"**).
3. **Explainable AI (XAI) via Grad-CAM**:
   - Uses exposed spatial feature maps ($1280 \times 7 \times 7$) combined with VBLL weights $\mu_W$ to render real-time **Grad-CAM heatmaps**.
   - Computes **Lesion Activation Load (%)** to clinically justify severity ratings (microaneurysms, hemorrhages, hard exudates).
4. **Framework-Free Edge Execution**:
   - **Zero PyTorch/TensorFlow on device**: Backbone feature extraction runs via **ONNX Runtime**, and Bayesian sampling runs in **pure NumPy**.
   - Total model footprint: **~30 MB FP32 ONNX**, peak RAM usage **< 870 MB**.
5. **Clinical Web Application (`demo_app.py`)**:
   - Fully offline Flask web application with patient authentication, SQLite screening history, interactive Grad-CAM heatmaps, animated pipeline replay, longitudinal care plans, and optional PyMuPDF PDF report export (`report_generator.py`).

---

## System Architecture

```
                                  [ Fundus Image Input ]
                                             │
                                             ▼
                       ┌──────────────────────────────────────────┐
                       │  Preprocessing (Fundus Crop + CLAHE 128) │
                       └─────────────────────┬────────────────────┘
                                             │
                                             ▼
                       ┌──────────────────────────────────────────┐
                       │   Stage 1: GANomaly Gate (FP32 ONNX)     │
                       │   Anomaly Score vs Threshold (0.6282)    │
                       └─────────────┬────────────────┬───────────┘
                                     │                │
                      [ Score ≤ 0.6282 ]            [ Score > 0.6282 ]
                                     │                │
                                     ▼                ▼
                           ┌──────────────────┐  ┌──────────────────────────────────────────┐
                           │   NORMAL GATE    │  │  Stage 2: EfficientNet-B0 (224x224)    │
                           │   Stop (~30 ms)  │  │  + VBLL Head (30 Posterior Samples)      │
                           └──────────────────┘  └────────────────────┬─────────────────────┘
                                                                      │
                                                                      ▼
                                                         ┌───────────────────────────┐
                                                         │ Grad-CAM Heatmap & Lesion │
                                                         │ Load Evaluation (~75 ms)  │
                                                         └────────────┬──────────────┘
                                                                      │
                                                                      ▼
                                                         ┌───────────────────────────┐
                                                         │ Clinical Report & Referral│
                                                         │ Output (< 200 ms Total)   │
                                                         └───────────────────────────┘
```

---

## Model Performance Summary

| Model / Stage | Architecture | Target / Task | Metric | Value | Deployment Format |
|---|---|---|---|---|---|
| **Stage 1 Gate** | GANomaly Generator (EDE) | Anomaly Detection | **Test AUC** | **0.9093** | FP32 ONNX (`14.6 MB`) |
| **Stage 2 Grader** | EfficientNet-B0 + VBLL | 5-Class DR Grading | **Test Accuracy** | **0.8321** | FP32 ONNX (`16.0 MB`) |
| **Stage 2 Grader** | EfficientNet-B0 + VBLL | Quadratic Weighted Kappa | **Test QWK** | **0.8783** | `vbll_head.npz` (`52 KB`) |

> **Quantization Empirical Note**: Static INT8 quantization was evaluated and rejected. INT8 caused GANomaly AUC to collapse and VBLL QWK to degrade due to fine-grained weight variance ($\sigma \approx 0.007$) being zeroed out. Deploying FP32 ONNX preserved full accuracy while maintaining sub-200 ms latency.

---

## Hardware Specifications & Bill of Materials (BOM)

The physical device couples a Raspberry Pi with custom fundus optics:

| Component | Function | Cost (INR) |
|---|---|:---:|
| **Raspberry Pi (4GB RAM)** | Primary Edge Compute Engine | ₹7,300 |
| **Official Active Cooler** | Thermal Management during continuous inference | ₹490 |
| **20D Ophthalmic Condensing Lens** | Fundus Image Magnification & Focus | ₹900 |
| **50:50 Beam Splitter Plate (20x20mm)** | Coaxial Light Path Alignment | ₹700 |
| **Dual Illumination Module (IR + White LEDs)** | Target Alignment (IR) & Image Capture (White) | ₹300 |
| **3D-Printed Frame Mount** | Rigid Optical Chassis & Camera Mounting | ₹700 |
| **Total Hardware Cost** | **Complete Portable Diagnostic Unit** | **₹10,390** |

---

## Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- Install runtime dependencies:
```bash
pip install -r deploy/raspberry_pi/requirements_pi.txt
```

### 2. Running the Inference CLI
```bash
cd deploy/raspberry_pi
python inference.py "path/to/fundus_image.jpg" --models models --force
```

### 3. Launching the Web Application
```bash
cd deploy/raspberry_pi
python demo_app.py --models models --port 5000
```
Open **`http://localhost:5000`** in your browser to view the clinical dashboard.

### 4. Benchmarking & Calibration Evaluation
```bash
cd deploy/raspberry_pi
python benchmark.py --models models --synthetic 30
python compute_ece.py --models models --data-root /path/to/datasets
```

---

## Repository Structure

```
DR_KAGGLE/
├── notebooks/
│   ├── stage1_ganomaly.ipynb              # Stage 1 GANomaly one-class training (Kaggle)
│   └── vblllayer.ipynb                    # Stage 2 EfficientNet-B0 + VBLL training (Kaggle)
├── deploy/
│   ├── clinical/
│   │   ├── DATASET_FORMAT.md              # Hospital dataset formatting specification
│   │   └── prepare_clinical_dataset.py    # Clinical dataset indexing & validation CLI
│   ├── kaggle_export/
│   │   ├── export-stage-1-ganomaly.ipynb  # Stage 1 PyTorch -> FP32 ONNX export & verification
│   │   └── export-stage2-vbll.ipynb       # Stage 2 PyTorch -> FP32 ONNX + vbll_head.npz export
│   └── raspberry_pi/
│       ├── demo_app.py                    # Offline Flask clinical web app & SQLite history
│       ├── inference.py                   # 2-Stage ONNX pipeline, VBLL sampling & Grad-CAM
│       ├── preprocess.py                  # Fundus crop & CLAHE preprocessing
│       ├── report_generator.py            # Optional server-side PyMuPDF PDF report generator
│       ├── benchmark.py                   # Per-stage latency benchmark CLI
│       ├── compute_ece.py                 # ECE, MCE, Brier & accuracy-coverage evaluation
│       ├── requirements_pi.txt            # Lightweight edge dependency list
│       ├── README.md                      # Edge deployment guide
│       ├── static/                        # Offline fonts, CSS, Tailwind & client PDF assets
│       └── models/                        # Deployed FP32 ONNX models, VBLL head & configs
│           ├── ganomaly_fp32.onnx
│           ├── stage1_deploy.json
│           ├── stage2_vbll_fp32.onnx
│           ├── vbll_head.npz
│           └── stage2_deploy.json
└── README.md
```

---

## License

Distributed under the MIT License. Developed for research and clinical decision support in low-resource healthcare settings.
