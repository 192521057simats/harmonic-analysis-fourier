# ⚡ Electrical Signal Analyzer
## Harmonic Analysis of Electrical Signals Using Fourier Series

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![Standard](https://img.shields.io/badge/IEEE%20Standard-519--2022-green.svg)](https://standards.ieee.org/)
[![License](https://img.shields.io/badge/Academic-2nd--Year%20College%20Project-teal.svg)](#)

A professional, modular, interactive engineering software dashboard designed for the 2nd-year Applied Mathematics and Electrical Engineering project **"Harmonic Analysis of Electrical Signals Using Fourier Series."**

Developed by a team of two students, this application implements rigorous mathematical computations, real-time waveform synthesis, Fast Fourier Transform (FFT) decomposition, automatic harmonic peak classification, digital harmonic removal simulation via Inverse FFT (IFFT), Total Harmonic Distortion (THD) evaluation according to IEEE Standard 519, and automated report generation in both **CSV** and **academic PDF** formats.

---

## 📑 Table of Contents
- [1. Key Features](#1-key-features)
- [2. System Architecture](#2-system-architecture)
- [3. Mathematical Formulations](#3-mathematical-formulations)
- [4. Dashboard Navigation & Modules](#4-dashboard-navigation--modules)
- [5. Installation & Execution (Windows)](#5-installation--execution-windows)
- [6. Verification & Automated Unit Tests](#6-verification--automated-unit-tests)
- [7. College Viva & Examination Questions](#7-college-viva--examination-questions)
- [8. Team Credits & Course Information](#8-team-credits--course-information)

---

## 1. Key Features

- **Professional Dark Engineering Theme:** Designed with a deep navy palette (`#0A0F1D`, `#111C35`), neon cyan (`#00F5D4`) and amber (`#F59E0B`) accents, responsive metric cards, and interactive Plotly charts.
- **Waveform Synthesis Engine:** Pure sinusoidal AC waves, bipolar square waves (infinite odd-harmonic Fourier expansion or ideal pulses), and non-linear distorted waveforms with custom harmonic percentage amplitudes and phase shifts.
- **Realistic Grid Presets:** Pre-loaded industrial profiles including Switch-Mode Power Supplies (SMPS), Variable Frequency Drives (VFD 6-pulse bridge), and Saturated Transformers.
- **Fast Fourier Transform (FFT):** Exact single-sided amplitude spectrum normalization ($2/N$ for AC bins, $1/N$ for DC and Nyquist), phase calculation, and adaptive harmonic peak detection.
- **Fourier Series Reconstruction:** Reconstruct complex signals from fundamental and selected harmonic orders, calculating goodness-of-fit ($R^2$ score) and Root Mean Squared Error (RMSE).
- **Harmonic Removal Simulator (Filter):** Selectively eliminate unwanted harmonic orders (e.g., 3rd, 5th, 7th) using frequency-domain notch filtering and synthesize the cleaned signal via Inverse FFT (IFFT).
- **Standardized THD Measurement:** Computes THD relative to fundamental ($THD_F$) and total signal ($THD_R$) per IEEE Standard 519-2022 with automated compliance ratings.
- **Multi-Signal Comparison Mode:** Side-by-side time-domain and frequency-domain evaluation of Sine, Square, and Distorted waveforms under identical fundamental parameters.
- **Automated Report Generation:**
  - **CSV Report:** Clean tabular data formatted for spreadsheet analysis.
  - **Academic PDF Report:** Formatted with ReportLab, containing metadata, embedded high-resolution 3-panel Matplotlib figures, harmonic analysis tables, and engineering conclusions.

---

## 2. System Architecture

The project adheres to a clean, modular structure:

```text
harmonic-analysis/
│
├── app.py                  # Main Streamlit interactive dashboard with multi-page navigation
├── signal_generator.py      # Mathematical waveform synthesis (Sine, Square, Distorted, Noise)
├── fourier_analysis.py      # FFT decomposition, auto peak detection, Fourier reconstruction
├── harmonic_filter.py       # Selective harmonic notch filter (IFFT) & IEEE 519 THD calculator
├── report_generator.py      # CSV export & ReportLab PDF compilation with embedded charts
├── test_modules.py          # Automated verification test suite for all mathematical operations
├── requirements.txt         # Production dependencies
└── README.md                # Comprehensive documentation and viva guide
```

---

## 3. Mathematical Formulations

### A. Non-Linear Distorted Signal Superposition
$$v(t) = V_{\text{DC}} + A_1 \sin(2\pi f_0 t + \phi_1) + \sum_{n=2}^{N} A_n \sin(2\pi n f_0 t + \phi_n) + \mathcal{N}(0, \sigma^2)$$

Where:
- $f_0$: Fundamental carrier frequency (Hz)
- $A_1$: Fundamental peak amplitude (V)
- $A_n$: Peak amplitude of $n^{\text{th}}$ harmonic (V)
- $\phi_n$: Phase angle of $n^{\text{th}}$ harmonic (radians or degrees)
- $\mathcal{N}(0, \sigma^2)$: Gaussian noise component

### B. Square Wave Fourier Series Expansion
$$v(t) = \frac{4A}{\pi} \sum_{k=1,3,5\dots}^{N} \frac{1}{k} \sin(2\pi k f_0 t)$$
*(A symmetrical square wave possesses only odd harmonic components falling off as $1/k$.)*

### C. Fast Fourier Transform & Single-Sided Normalization
For a sampled signal $x[m]$ of length $N$:
$$X[k] = \sum_{m=0}^{N-1} x[m] e^{-j 2\pi k m / N}$$
The single-sided peak amplitude spectrum $A[k]$ is normalized as:
$$A[0] = \frac{|X[0]|}{N} \quad (\text{DC component})$$
$$A[k] = \frac{2|X[k]|}{N} \quad \text{for } 1 \le k < \frac{N}{2}$$
$$A\left[\frac{N}{2}\right] = \frac{\left|X\left[\frac{N}{2}\right]\right|}{N} \quad (\text{Nyquist component if } N \text{ is even})$$

### D. Total Harmonic Distortion (IEEE Standard 519)
$$\text{THD}_F = \frac{\sqrt{\sum_{n=2}^{K} V_{n,\text{RMS}}^2}}{V_{1,\text{RMS}}} \times 100\% = \frac{\sqrt{\sum_{n=2}^{K} V_{n,\text{peak}}^2}}{V_{1,\text{peak}}} \times 100\%$$

$$\text{THD}_R = \frac{\sqrt{\sum_{n=2}^{K} V_{n,\text{RMS}}^2}}{\sqrt{V_{1,\text{RMS}}^2 + \sum_{n=2}^{K} V_{n,\text{RMS}}^2}} \times 100\%$$

### E. Selective Frequency-Domain Filtering & Inverse FFT
To remove harmonic order $h$:
$$X_{\text{filtered}}[k] = \begin{cases} 0, & \text{if } |f_k - h \cdot f_0| \le \Delta f \text{ or } |f_k + h \cdot f_0| \le \Delta f \\ X[k], & \text{otherwise} \end{cases}$$
$$v_{\text{filtered}}(t) = \text{Re}\left( \frac{1}{N} \sum_{k=0}^{N-1} X_{\text{filtered}}[k] e^{j 2\pi k m / N} \right)$$

---

## 4. Dashboard Navigation & Modules

| Section | Icon | Primary Objective |
| :--- | :---: | :--- |
| **Home** | 🏠 | Real-time waveform preview, key power metric cards ($f_0$, $V_{pk}$, $V_{rms}$, THD), workflow overview, and electrical engineering harmonic overview. |
| **Signal Generator** | ⚡ | Configure waveforms, adjust fundamental parameters, inject individual harmonics (3rd to 11th) with phase control, load industrial presets, and verify Nyquist limits. |
| **Fourier Analysis** | 📊 | Real FFT spectrum with automatic harmonic peak detection, tabulated harmonic order breakdown, and Fourier series waveform reconstruction with residual error $e(t)$ and $R^2$ fit scores. |
| **THD & Results** | 🎯 | Digital harmonic removal simulator, before/after filtering waveforms and spectra comparisons, THD reduction metrics, and multi-signal comparison mode (Sine vs Square vs Distorted). |
| **About Project** | 📚 | Interactive educational learning panel with LaTeX formulas, structured CSV report export, and academic PDF report compilation via ReportLab. |

---

## 5. Installation & Execution (Windows)

### Step 1: Open PowerShell or Command Prompt
Navigate to the project root directory:
```powershell
cd c:\Users\Asus\anime-stream
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Application
You can launch directly from the workspace root:
```powershell
streamlit run app.py
```
Or from within the `harmonic-analysis` subfolder:
```powershell
cd harmonic-analysis
streamlit run app.py
```

The application will launch automatically in your default web browser at `http://localhost:8501`.

---

## 6. Verification & Automated Unit Tests

A comprehensive verification script is included to confirm mathematical precision, FFT amplitude normalization, filtering accuracy, and report generation:

```powershell
python harmonic-analysis\test_modules.py
```

**Verification Results:**
- **Test 1 (Pure Sine):** Amplitude = 10.000 V, RMS = 7.071 V, THD = 0.00% `[PASS]`
- **Test 2 (Distorted & Notch Filter):** Initial THD = 35.00%, Filtered (H3 suppressed) THD = 18.03%, Absolute Reduction = 16.97% `[PASS]`
- **Test 3 (Fourier Reconstruction):** $R^2$ Score = 98.80%, RMSE = 0.5430 V `[PASS]`
- **Test 4 (Report Generation):** CSV (2,076 characters) & PDF (244,432 bytes) successfully compiled `[PASS]`

---

## 7. College Viva & Examination Questions

**Q1: What is the physical origin of harmonics in electrical power systems?**
> **Answer:** Harmonics are generated by non-linear loads—devices that draw current that is not proportional to the applied sinusoidal voltage. Common examples include diode-bridge rectifiers, switch-mode power supplies, variable speed drives, and saturated magnetic cores in transformers.

**Q2: What is the difference between Fourier Series and the Fast Fourier Transform (FFT)?**
> **Answer:** Fourier Series is an analytical continuous-time mathematical representation expressing a continuous periodic function as an infinite sum of harmonically related sinusoids. The FFT is an efficient $\mathcal{O}(N \log N)$ algorithm for computing the Discrete Fourier Transform (DFT) on sampled, finite-length digital sequences.

**Q3: Why are triplen harmonics (3rd, 9th, 15th) particularly dangerous in three-phase power systems?**
> **Answer:** In balanced three-phase systems, triplen harmonics are zero-sequence components that are phase-shifted by $3 \times 120^\circ = 360^\circ \equiv 0^\circ$ (in phase). Consequently, rather than canceling out in the neutral conductor, they add constructively: $I_{\text{neutral}} = 3 \times I_3$. This can cause extreme neutral overheating and fire hazards even when phase currents appear balanced.

**Q4: What is the theoretical THD of an ideal square wave?**
> **Answer:** An ideal symmetrical square wave consists of only odd harmonics with amplitude $A_n = 4A / (\pi n)$. Computing the ratio of the RMS of all higher harmonics to the fundamental yields:
> $$\text{THD} = \sqrt{\frac{\sum_{k=1}^{\infty} \frac{1}{(2k+1)^2}}{1}} = \sqrt{\frac{\pi^2}{8} - 1} \approx 48.34\%$$

**Q5: What are the voltage distortion limits specified by IEEE Standard 519?**
> **Answer:** For low-voltage distribution systems ($\le 1.0\text{ kV}$) at the Point of Common Coupling (PCC), IEEE Standard 519-2022 mandates that individual voltage harmonic components must not exceed **3.0%**, and the Total Harmonic Distortion (THD) must not exceed **5.0%**.

---

## 8. Team Credits & Course Information

- **Course:** Applied Mathematics / Electrical Engineering (2nd Year Project)
- **Project Title:** Harmonic Analysis of Electrical Signals Using Fourier Series
- **Team Size:** 2 Students (Collaborative Engineering Project)
- **Frameworks:** Python 3, Streamlit, NumPy, SciPy, Plotly, Pandas, ReportLab, Matplotlib
