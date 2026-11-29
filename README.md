# Bearing Fault Classification with Generalization Benchmarking

A leak-free generalization benchmark for vibration-based bearing fault diagnosis on the Case Western Reserve University (CWRU) dataset (`40` drive-end recordings, `4` classes). It stress-tests supervised models (**SVM**, **Random Forest**, **XGBoost**) and unsupervised detectors (**Isolation Forest**, **DBSCAN**) across motor load shifts, unseen fault severities, filter cutoffs, and additive Gaussian sensor noise.

---

## Key Findings

| Benchmark Axis | Regime / Metric | Key Result | Detailed Report |
| :--- | :--- | :--- | :--- |
| **Motor Load Transfer** | Leave-One-Load-Out (`0–3 HP`) | RF **`0.9852`**, XGB **`0.9835`**, SVM **`0.9760`** Macro-F1 | [phase4_summary.md](results/phase4_summary.md) |
| **Unseen Fault Severity** | Cross-Severity (`0.007"`, `0.014"`, `0.021"`) | Collapses to RF `0.6112`, SVM `0.5968`, XGB `0.4871` (`sev_0.014`: `0.2482–0.3747`) | [phase4_summary.md](results/phase4_summary.md) |
| **Unsupervised Detection** | Isolation Forest / DBSCAN (`LOLO`) | Normal-only AUROC `0.9650` (`1.0000` RMS baseline); DBSCAN `0.1584` ARI | [phase5_summary.md](results/phase5_summary.md) |
| **Sensor Noise (`5 dB` Var B)** | Clean-trained models under fixed noise floor | RF & XGB collapse to **`0.0000`** Normal recall; SVM holds `0.9315` (`0.4253` F1) | [phase6_summary.md](results/phase6_summary.md) |
| **Cutoff Sensitivity** | RF across `3000–5000 Hz` & unfiltered | LOLO stays `~0.98–0.99`; `sev_0.014` fails across every cutoff | [phase6c_cutoff_summary.md](results/phase6c_cutoff_summary.md) |
| **Noise Extrapolation** | Train `clean + 20 & 10 dB` → test unseen `5 dB` Var B | **RBF-SVM** recovers (**`0.8873`** F1, `0.9979` Normal rec.); RF (`0.6291`) & XGB (`0.7032`) fail | [phase6d_summary.md](results/phase6d_summary.md) |

Full cross-phase synthesis: [results/phase7_analysis.md](results/phase7_analysis.md)

![Phase 6d Noise Augmentation Extrapolation](results/fig_phase6d_extrapolation.png)

---

## Methodology & Leakage Controls

- **Dataset (`40` recordings + `109.mat` control):** Healthy Normal baselines (`97.mat`–`100.mat`, `48 kHz` resampled `1:4` to `12 kHz`) plus `12 kHz` Inner Race, Ball, and 6-o'clock Outer Race faults (`0.007"`, `0.014"`, `0.021"` across `0–3 HP`).
- **Sampling-Rate Leakage Guard:** `48 kHz` downsampled baselines retain `+16.24 dB` excess power above `4 kHz` relative to native `12 kHz` recordings (`109.mat` vs `105.mat`). All signals pass through a zero-phase 8th-order `3500 Hz` Butterworth low-pass filter before windowing (`2048` samples, `50%` overlap) and `21`-feature extraction (time, spectral, and `1500–3000 Hz` Hilbert envelope).
- **Strict File-Level Isolation:** Windows from the same continuous recording never cross train/validation/test boundaries across LOLO (`4` folds) or Cross-Severity (`3` folds) splits.
- **Two Noise Formulations:** Proportional per-file SNR (**Variant A**) and fixed physical noise floor scaled to median fault AC power (**Variant B**, where quieter Normal recordings experience lower effective SNR).

---

## Quickstart

### 1. Environment & Core Benchmark (`Ubuntu Linux`, Python `3.14.4`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/phase1_data_verify.py
python src/download_control_file.py
python src/phase2_diagnostics.py
python src/phase2b_leakage_fix.py
python src/phase2_features.py
python src/phase3_splits.py
python src/phase4_train_eval.py
python src/phase4b_class_severity_means.py
python src/phase5_unsupervised.py
python src/phase5b_cluster_files.py
python src/phase6_noise_robustness.py
python src/phase6b_power_above_3500.py
python src/phase6b_noise_confusion.py
python src/phase6c_cutoff_sensitivity.py
python src/phase6d_noise_augmentation.py
```

### 2. Local Interactive Demo (`demo/`)

Requires Phase 1–6 outputs plus web server packages (`pip install fastapi uvicorn joblib python-multipart`).

```bash
python demo/prepare_demo.py
uvicorn demo.app:app --reload
```

Tests unseen `3 HP` (`lolo_3`) preset recordings or uploaded `.mat` files under selectable `Variant A`/`B` noise using both **Clean RF** and **Noise-Aug RBF-SVM** (`clean + 20 & 10 dB` trained; `5 dB` unseen).

---

## Core Limitations

1. **Single Normal Recording per Load:** Only one baseline recording exists per load (`58` windows at `0 HP`; `117` at `1–3 HP`), acquired at `48 kHz` (`~0.0446` RMS vs. `>=0.0663` for faults), simplifying amplitude-based Normal detection (`1.0000` RMS novelty AUROC).
2. **Cross-Severity Failure & Augmentation Trade-off:** Inner folds tune across loads rather than defect depths; heavy Variant B noise augmentation (`aug_both_20_10`) further lowers clean Cross-Severity F1 (`SVM: 0.5968 → 0.5184`, `RF: 0.6112 → 0.4901`) by masking subtle `0.007"` faults.
3. **Ball Fault Resonance Smearing:** Rolling motion yields weak envelope ratios (`1.36–1.90` at BSF vs. `1.38` Normal), causing DBSCAN to merge Ball and Normal recordings.
4. **3500 Hz Low-Pass Energy Loss:** Removes `44.36%` of raw Outer Race power (`52.31%` at `0.014"`), sacrificing high-frequency fault energy to prevent hardware roll-off leakage.

---

## Repository Layout

```text
.
├── src/                 # Benchmark pipeline scripts (phases 1–6d)
├── demo/                # Local FastAPI fault diagnosis demo and bundle builder
├── results/             # Tracked summaries (*.md) and figures (fig_*.png); local CSV/JSON outputs
├── data/                # Local downloaded .mat files (raw/) and processed caches (not tracked)
├── .gitignore           # Ignored data, caches, binaries, and generated CSVs
├── LICENSE              # MIT license
├── README.md            # Project overview and usage
└── requirements.txt     # Core benchmark Python dependencies
```

---

## License

The code in this repository is released under the MIT License (see LICENSE). The CWRU data files are not part of this repository and remain subject to the terms of the CWRU Bearing Data Center.

---

## Data Credit

Vibration recordings were collected by the Bearing Data Center at the Case School of Engineering, Case Western Reserve University (CWRU).
