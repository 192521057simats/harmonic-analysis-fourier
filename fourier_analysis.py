"""
Fourier Analysis Module
========================
Harmonic Analysis of Electrical Signals Using Fourier Series
Authors: 2nd-Year Electrical Engineering Team

This module provides rigorous frequency-domain analysis:
1. Fast Fourier Transform (FFT) with exact single-sided normalization:
   - Proper scaling (2/N for AC bins, 1/N for DC and Nyquist bins)
   - Phase calculation in radians and degrees
2. Automatic Harmonic Peak Detection:
   - Fundamental frequency detection
   - Adaptive tolerance search for integer harmonics (n * f0)
   - Harmonic classification (Fundamental, Even, Odd, Triplen)
   - Pandas DataFrame generation for inspection and reporting
3. Fourier Signal Reconstruction:
   - Reconstruct waveform from fundamental and selected harmonics
   - Residual error computation and Mean Squared Error (MSE)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


def compute_fourier_spectrum(
    signal: np.ndarray,
    sampling_rate: float,
) -> Dict[str, np.ndarray]:
    """
    Perform Fast Fourier Transform (FFT) on a real-valued electrical signal
    with mathematically exact one-sided amplitude normalization.

    Parameters:
        signal: 1D array of instantaneous voltages [V]
        sampling_rate: Sampling frequency Fs in Hz

    Returns:
        Dictionary containing:
            - 'frequencies': 1D array of frequency bins [Hz]
            - 'amplitudes': Single-sided peak amplitudes [V]
            - 'rms_amplitudes': Single-sided RMS amplitudes [V]
            - 'phases_rad': Phase angles in radians
            - 'phases_deg': Phase angles in degrees
            - 'raw_fft': Complex rfft array
            - 'N': Number of samples
    """
    N = len(signal)
    if N == 0:
        empty = np.array([])
        return {
            "frequencies": empty,
            "amplitudes": empty,
            "rms_amplitudes": empty,
            "phases_rad": empty,
            "phases_deg": empty,
            "raw_fft": empty,
            "N": 0,
        }

    # Real FFT (exploits Hermitian symmetry for real-valued signals)
    fft_complex = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(N, d=1.0 / sampling_rate)

    # One-sided amplitude scaling:
    # DC (bin 0) is scaled by 1/N
    # Positive AC frequencies are scaled by 2/N
    # If N is even, the Nyquist bin (last bin) is scaled by 1/N
    magnitudes = np.abs(fft_complex)
    amplitudes = (2.0 / N) * magnitudes
    amplitudes[0] = magnitudes[0] / N  # DC component

    if N % 2 == 0 and len(amplitudes) > 1:
        amplitudes[-1] = magnitudes[-1] / N  # Nyquist component

    # RMS amplitude: V_rms = V_peak / sqrt(2) for AC components; V_dc for DC bin
    rms_amplitudes = amplitudes / np.sqrt(2.0)
    rms_amplitudes[0] = amplitudes[0]

    # Phase angles: angle of complex coefficients
    phases_rad = np.angle(fft_complex)
    phases_deg = np.rad2deg(phases_rad)

    return {
        "frequencies": frequencies,
        "amplitudes": amplitudes,
        "rms_amplitudes": rms_amplitudes,
        "phases_rad": phases_rad,
        "phases_deg": phases_deg,
        "raw_fft": fft_complex,
        "N": N,
        "sampling_rate": sampling_rate,
    }


def find_fundamental_frequency(
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
    min_freq: float = 5.0,
) -> Tuple[float, float, int]:
    """
    Locate the fundamental frequency component (the dominant AC component).

    Parameters:
        frequencies: Array of FFT frequency bins [Hz]
        amplitudes: Array of FFT amplitudes [V]
        min_freq: Minimum frequency threshold to ignore DC and slow drift

    Returns:
        (fund_freq, fund_amp, fund_bin_idx)
    """
    if len(frequencies) == 0:
        return 0.0, 0.0, 0

    valid_mask = frequencies >= min_freq
    if not np.any(valid_mask):
        return 0.0, 0.0, 0

    valid_indices = np.where(valid_mask)[0]
    best_relative_idx = np.argmax(amplitudes[valid_mask])
    best_idx = valid_indices[best_relative_idx]

    fund_freq = float(frequencies[best_idx])
    fund_amp = float(amplitudes[best_idx])

    return fund_freq, fund_amp, int(best_idx)


def identify_harmonics(
    spectrum: Dict[str, np.ndarray],
    configured_f0: Optional[float] = None,
    max_harmonic: int = 15,
    relative_threshold_pct: float = 0.5,
) -> Tuple[List[Dict], pd.DataFrame]:
    """
    Automatically identify harmonic spectral peaks up to `max_harmonic`.
    Calculates exact frequency, peak amplitude, RMS amplitude, relative
    percentage, and phase for each harmonic order n = 1, 2, ..., max_harmonic.

    Parameters:
        spectrum: Output dict from compute_fourier_spectrum
        configured_f0: Known fundamental frequency from generator (if available)
        max_harmonic: Highest harmonic order to search (default: 15)
        relative_threshold_pct: Minimum % of fundamental to consider active (default: 0.5%)

    Returns:
        (harmonics_list, harmonics_df)
    """
    frequencies = spectrum["frequencies"]
    amplitudes = spectrum["amplitudes"]
    phases_rad = spectrum["phases_rad"]
    phases_deg = spectrum["phases_deg"]
    N = spectrum["N"]
    Fs = spectrum["sampling_rate"]

    if len(frequencies) == 0:
        return [], pd.DataFrame()

    # Determine fundamental frequency
    detected_f0, detected_amp, f0_idx = find_fundamental_frequency(frequencies, amplitudes)
    fund_freq = configured_f0 if (configured_f0 is not None and configured_f0 > 0) else detected_f0

    if fund_freq <= 0:
        fund_freq = 50.0  # safe default

    # Frequency resolution of FFT
    df = Fs / N if N > 0 else 1.0
    # Search bandwidth around integer harmonic target
    tolerance = max(fund_freq * 0.05, 1.5 * df)

    harmonics_list = []
    fund_amp = 0.0

    for n in range(1, max_harmonic + 1):
        target_f = n * fund_freq
        if target_f > frequencies[-1]:
            break  # Exceeds Nyquist limit

        # Search window
        window_mask = np.abs(frequencies - target_f) <= tolerance
        if np.any(window_mask):
            window_indices = np.where(window_mask)[0]
            peak_relative_idx = np.argmax(amplitudes[window_mask])
            peak_idx = window_indices[peak_relative_idx]

            actual_f = float(frequencies[peak_idx])
            peak_amp = float(amplitudes[peak_idx])
            phase_r = float(phases_rad[peak_idx])
            phase_d = float(phases_deg[peak_idx])
        else:
            actual_f = float(target_f)
            peak_amp = 0.0
            phase_r = 0.0
            phase_d = 0.0
            peak_idx = -1

        if n == 1:
            fund_amp = peak_amp

        # Classification
        if n == 1:
            category = "Fundamental (f₀)"
        elif n % 3 == 0:
            category = f"Triplen ({n}f₀ - Odd Zero-Seq)"
        elif n % 2 == 0:
            category = f"Even Harmonic ({n}f₀)"
        else:
            category = f"Odd Harmonic ({n}f₀)"

        rel_pct = (peak_amp / fund_amp * 100.0) if fund_amp > 1e-9 else 0.0
        v_rms = peak_amp / np.sqrt(2.0)
        is_active = rel_pct >= relative_threshold_pct

        harmonics_list.append({
            "order": n,
            "category": category,
            "target_frequency": target_f,
            "measured_frequency": actual_f,
            "peak_amplitude": peak_amp,
            "rms_amplitude": v_rms,
            "relative_percent": rel_pct,
            "phase_deg": phase_d,
            "phase_rad": phase_r,
            "bin_index": peak_idx,
            "is_active": is_active,
        })

    # Build clean Pandas DataFrame
    df_rows = []
    for h in harmonics_list:
        df_rows.append({
            "Order (n)": f"H{h['order']}",
            "Type": h["category"],
            "Frequency (Hz)": round(h["measured_frequency"], 2),
            "Peak Voltage (V)": round(h["peak_amplitude"], 4),
            "RMS Voltage (V)": round(h["rms_amplitude"], 4),
            "Relative to Fundamental (%)": round(h["relative_percent"], 2),
            "Phase (°)": round(h["phase_deg"], 1),
            "Status": "Significant" if h["is_active"] else "Negligible",
        })

    harmonics_df = pd.DataFrame(df_rows)
    return harmonics_list, harmonics_df


def reconstruct_signal_from_harmonics(
    t: np.ndarray,
    harmonics_list: List[Dict],
    selected_orders: Optional[List[int]] = None,
    dc_offset: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Reconstruct the time-domain waveform using Fourier Series synthesis:
    v_recon(t) = V_dc + sum_{n in selected} A_n * cos(2*pi*f_n*t + phi_n)

    Parameters:
        t: Time array [s]
        harmonics_list: List of harmonic dictionaries from identify_harmonics
        selected_orders: List of harmonic orders (e.g. [1, 3, 5]) to include.
                         If None, includes all active harmonics.
        dc_offset: DC voltage component [V]

    Returns:
        (reconstructed_signal, component_traces_dict)
    """
    reconstructed = np.full_like(t, dc_offset, dtype=np.float64)
    components = {}

    if selected_orders is None:
        selected_orders = [h["order"] for h in harmonics_list if h.get("is_active", True)]

    selected_orders_set = set(selected_orders)

    for h in harmonics_list:
        n = h["order"]
        if n in selected_orders_set:
            amp = h["peak_amplitude"]
            freq = h["measured_frequency"]
            phase_rad = h["phase_rad"]
            # Cosine basis matches standard complex FFT phase: Real(X * e^(j*w*t))
            trace = amp * np.cos(2.0 * np.pi * freq * t + phase_rad)
            components[f"H{n}"] = trace
            reconstructed += trace

    return reconstructed, components


def compute_reconstruction_error(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> Dict[str, float]:
    """
    Compute residual error and goodness of fit between original and reconstructed signal.

    Returns:
        dict with MSE, RMSE, MaxError, and R2 Fit Percentage.
    """
    error = original - reconstructed
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    max_err = float(np.max(np.abs(error)))

    total_var = np.var(original)
    if total_var > 1e-12:
        r2 = max(0.0, float(1.0 - (mse / total_var))) * 100.0
    else:
        r2 = 100.0 if mse < 1e-9 else 0.0

    return {
        "mse": mse,
        "rmse": rmse,
        "max_error": max_err,
        "r2_percent": r2,
        "error_signal": error,
    }


def compute_trigonometric_fourier_coefficients(
    signal: np.ndarray,
    t: np.ndarray,
    fundamental_freq: float,
    max_harmonic: int = 15,
) -> Dict:
    """
    Compute trigonometric Fourier Series coefficients (a0, an, bn, Cn)
    via numerical trapezoidal integration over the sampled period(s):
        f(t) = a0/2 + sum [ an*cos(n*w0*t) + bn*sin(n*w0*t) ]
        Cn = sqrt(an^2 + bn^2),  w0 = 2*pi*f0
    """
    if len(signal) < 2 or len(t) < 2 or fundamental_freq <= 0:
        return {"omega0": 0.0, "a0": 0.0, "dc_offset": 0.0, "coefficients": []}

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    dt = t[1] - t[0]
    total_dur = (t[-1] - t[0]) + dt
    omega0 = 2.0 * np.pi * fundamental_freq

    a0 = float((2.0 / total_dur) * trapz_fn(signal, t))
    coeffs = []
    for n in range(1, max_harmonic + 1):
        angle = n * omega0 * t
        an = float((2.0 / total_dur) * trapz_fn(signal * np.cos(angle), t))
        bn = float((2.0 / total_dur) * trapz_fn(signal * np.sin(angle), t))
        cn = float(np.sqrt(an**2 + bn**2))
        coeffs.append({
            "order": n,
            "parity": "Odd" if n % 2 != 0 else "Even",
            "frequency": n * fundamental_freq,
            "omega_n": n * omega0,
            "a_n": an,
            "b_n": bn,
            "C_n": cn,
        })

    return {
        "omega0": float(omega0),
        "a0": a0,
        "dc_offset": a0 / 2.0,
        "coefficients": coeffs,
    }
