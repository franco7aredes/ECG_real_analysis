# ECG Denoising in Bounded Variation ($BV$) Spaces

[![Overleaf Report](https://img.shields.io/badge/Report-Overleaf-47A141?logo=overleaf&logoColor=white)](https://www.overleaf.com/project/6b32f61f1509d2dfd6e33dab/share#a50533700947a09dcc742184017059a46d422c7aee761ebf)

A rigorous mathematical and clinical comparison of **1D Total Variation (TV) Denoising** in Bounded Variation ($BV$) spaces versus classical **$L^2$ Tikhonov ($H^1$) regularization** and **Butterworth filtering** on real electrocardiographic (ECG) signals from the PhysioNet *MIT-BIH Noise Stress Test Database* (`nstdb`).

## Motivation

Standard linear and $L^2$-regularized filters penalize the squared derivative $\int \vert{}u'(t)\vert{}^2\,dt$, which forces smoothness ($u \in H^1 \subset AC$) and inevitably attenuates sharp, high-slope clinical features such as **QRS complexes (R-peaks)**.

By formulating denoising in the space of functions of **Bounded Variation ($BV$)** via the 1D Rudin-Osher-Fatemi (ROF) functional,
$$\min_{x \in \mathbb{R}^N} \frac{1}{2}\Vert{}x - y\Vert{}_2^2 + \lambda \sum_{i=0}^{N-2} \vert{}x_{i+1} - x_i\vert{},$$
the penalty allows steep transitions while suppressing high-frequency oscillations. This project implements **Condat's exact $O(N)$ direct algorithm** from scratch, verifies global optimality via **Karush-Kuhn-Tucker (KKT)** conditions, and evaluates denoising performance using both functional-analytic norms ($L^1, L^2, L^\infty, \text{TV}$) and clinical R-peak amplitude retention.

## Repository Structure

```text
ecg-bv-denoising/
├── data/
│   ├── raw/                  # Cached PhysioNet records (.gitignore)
│   └── processed/            # Exported sweep CSVs (.gitignore)
├── src/
│   ├── data_loader.py        # Aligned clean (mitdb) & noisy (nstdb) ECG loader
│   ├── filters/
│   │   ├── tv_condat.py      # Exact O(N) 1D TV denoising (Condat, 2013)
│   │   └── baselines.py      # Baseline wander HPF, Tikhonov (L2), Butterworth
│   └── metrics/
│       ├── functional.py     # Discrete L1, L2, L_inf norms, SNR, and TV
│       └── clinical.py       # R-peak detection and amplitude retention
├── scripts/
│   ├── inspect_data.py       # Single-record inspection and preview plot
│   ├── run_experiments.py    # Regularization sweeps & Pareto trade-off plots
│   └── run_all.py            # End-to-end reproducible CLI pipeline
├── tests/
│   ├── test_tv_condat.py     # Mathematical invariants & KKT optimality tests
│   └── test_metrics.py       # Functional & clinical metric unit tests
├── report/
│   ├── main.tex              # Formal LaTeX report (Real Analysis + Clinical)
│   └── figures/              # High-resolution exported figures
├── requirements.txt
└── README.md

## Setup & Usage

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run the unit test suite (including KKT optimality checks):**
   ```bash
   python -m pytest -v
   ```

3. **Run the full experimental pipeline across SNR regimes (`118e12`, `118e06`, `118e00`):**
   ```bash
   python -m scripts.run_all
   ```

4. **Run a custom single-record experiment:**
   ```bash
   python -m scripts.run_experiments --record 118e06 --start 300 --duration 10
   ```
