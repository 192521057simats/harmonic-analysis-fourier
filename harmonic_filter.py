"""
Harmonic Filter & THD Calculator Module
========================================
Harmonic Analysis of Electrical Signals Using Fourier Series
Authors: 2nd-Year Electrical Engineering Team

This module provides:
1. Selective Frequency-Domain Harmonic Removal Filter (Notch suppression via FFT/IFFT)
2. Total Harmonic Distortion (THD) Calculations according to IEEE Standard 519
3. Before-and-After Filtering Comparative Analysis
4. Industrial & Power System Grid Compliance Interpretation (IEEE 519 / IEC 61000)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from fourier_analysis import compute_fourier_spectrum, identify_harmonics


def calculate_thd_from_harmonics(
    harmonics_list: List[Dict],
    max_harmonic_order: Optional[int] = None,
) -> Dict[str, float]:
    """
    Calculate Total Harmonic Distortion (THD) using integer harmonic components:
    
                   sqrt( V2² + V3² + V4² + ... + Vn² )
        THD (%) = ───────────────────────────────────── × 100%
                                   V1

    Where V1 is the fundamental RMS (or peak) voltage, and V2..Vn are higher harmonic voltages.

    Parameters:
        harmonics_list: List of harmonic dictionaries from identify_harmonics()
        max_harmonic_order: Maximum harmonic order to sum (default: all available)

    Returns:
        dict containing:
            - 'thd_percent': THD relative to fundamental (THD_F) [%]
            - 'thd_r_percent': THD relative to total RMS (THD_R) [%]
            - 'fundamental_peak': Peak voltage of fundamental [V]
            - 'fundamental_rms': RMS voltage of fundamental [V]
            - 'harmonic_rms': Combined RMS voltage of all harmonics [V]
            - 'harmonic_peak_rss': Root-sum-square of harmonic peaks [V]
            - 'individual_contributions': Dict mapping harmonic order -> contribution %
    """
    if not harmonics_list:
        return {
            "thd_percent": 0.0,
            "thd_r_percent": 0.0,
            "fundamental_peak": 0.0,
            "fundamental_rms": 0.0,
            "harmonic_rms": 0.0,
            "harmonic_peak_rss": 0.0,
            "individual_contributions": {},
        }

    fund_dict = harmonics_list[0]
    v1_peak = float(fund_dict.get("peak_amplitude", 0.0))
    v1_rms = float(fund_dict.get("rms_amplitude", 0.0))

    if v1_peak <= 1e-9:
        return {
            "thd_percent": 0.0,
            "thd_r_percent": 0.0,
            "fundamental_peak": 0.0,
            "fundamental_rms": 0.0,
            "harmonic_rms": 0.0,
            "harmonic_peak_rss": 0.0,
            "individual_contributions": {},
        }

    sum_sq_rms = 0.0
    sum_sq_peak = 0.0
    sum_sq_odd_rms = 0.0
    sum_sq_even_rms = 0.0
    contributions = {}

    for h in harmonics_list[1:]:
        n = h["order"]
        if max_harmonic_order is not None and n > max_harmonic_order:
            continue

        vn_peak = h.get("peak_amplitude", 0.0)
        vn_rms = h.get("rms_amplitude", 0.0)

        sum_sq_rms += vn_rms ** 2
        sum_sq_peak += vn_peak ** 2
        if n % 2 != 0:
            sum_sq_odd_rms += vn_rms ** 2
        else:
            sum_sq_even_rms += vn_rms ** 2
        contributions[n] = (vn_peak / v1_peak) * 100.0

    harmonic_rms = float(np.sqrt(sum_sq_rms))
    harmonic_peak_rss = float(np.sqrt(sum_sq_peak))
    odd_harmonic_rms = float(np.sqrt(sum_sq_odd_rms))
    even_harmonic_rms = float(np.sqrt(sum_sq_even_rms))

    # IEEE Standard 519: THD_F = (Harmonic RMS / Fundamental RMS) * 100
    thd_f = (harmonic_rms / v1_rms) * 100.0 if v1_rms > 0 else 0.0
    odd_thd = (odd_harmonic_rms / v1_rms) * 100.0 if v1_rms > 0 else 0.0
    even_thd = (even_harmonic_rms / v1_rms) * 100.0 if v1_rms > 0 else 0.0

    # THD relative to total signal: THD_R = sqrt(sum Vn^2 / (V1^2 + sum Vn^2))
    total_rss = np.sqrt(v1_rms**2 + harmonic_rms**2)
    thd_r = (harmonic_rms / total_rss) * 100.0 if total_rss > 0 else 0.0

    return {
        "thd_percent": round(thd_f, 2),
        "thd_r_percent": round(thd_r, 2),
        "odd_thd_percent": round(odd_thd, 2),
        "even_thd_percent": round(even_thd, 2),
        "fundamental_peak": round(v1_peak, 4),
        "fundamental_rms": round(v1_rms, 4),
        "harmonic_rms": round(harmonic_rms, 4),
        "harmonic_peak_rss": round(harmonic_peak_rss, 4),
        "individual_contributions": contributions,
    }


def remove_harmonics_fft(
    signal: np.ndarray,
    sampling_rate: float,
    fundamental_freq: float,
    harmonics_to_remove: List[int],
    attenuation_factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Remove or attenuate specified harmonic components from an electrical signal
    using frequency-domain notch filtering via complex FFT and Inverse FFT (IFFT).

    Preserves both positive and negative frequency symmetry, ensuring
    the resulting filtered signal is strictly real-valued.

    Parameters:
        signal: 1D input voltage array [V]
        sampling_rate: Sampling frequency Fs [Hz]
        fundamental_freq: Fundamental frequency f0 [Hz]
        harmonics_to_remove: List of harmonic orders (e.g. [3, 5, 7])
        attenuation_factor: 1.0 = completely eliminate (0 gain), 0.5 = 50% reduction

    Returns:
        (filtered_signal, original_fft_spectrum, filtering_stats)
    """
    N = len(signal)
    if N == 0 or not harmonics_to_remove:
        return signal.copy(), np.zeros(0), {}

    # Complex two-sided FFT
    X = np.fft.fft(signal)
    freqs = np.fft.fftfreq(N, d=1.0 / sampling_rate)

    # Frequency bin spacing
    df = sampling_rate / N
    # Bandwidth around target harmonic to account for any spectral spread
    bandwidth = max(fundamental_freq * 0.04, 1.5 * df)

    modified_X = X.copy()
    attenuation_factor = np.clip(attenuation_factor, 0.0, 1.0)
    gain = 1.0 - attenuation_factor  # 0.0 for full removal

    bins_modified = 0
    removed_details = {}

    for h in harmonics_to_remove:
        if h <= 1:
            continue  # Protect fundamental frequency from accidental removal!

        target_f = h * fundamental_freq
        # Locate positive frequency bins
        pos_mask = np.abs(freqs - target_f) <= bandwidth
        # Locate symmetric negative frequency bins
        neg_mask = np.abs(freqs + target_f) <= bandwidth

        combined_mask = pos_mask | neg_mask
        num_target_bins = np.sum(combined_mask)

        if num_target_bins > 0:
            modified_X[combined_mask] *= gain
            bins_modified += num_target_bins
            removed_details[h] = {
                "harmonic": h,
                "target_freq": target_f,
                "attenuation_pct": attenuation_factor * 100.0,
                "bins_affected": int(num_target_bins),
            }

    # Inverse FFT to synthesize time-domain signal
    filtered_complex = np.fft.ifft(modified_X)
    # Discard tiny numerical imaginary residual (< 1e-14)
    filtered_signal = np.real(filtered_complex)

    stats = {
        "harmonics_removed": harmonics_to_remove,
        "bins_modified": bins_modified,
        "attenuation_factor": attenuation_factor,
        "details": removed_details,
    }

    return filtered_signal, modified_X, stats


def compare_signals(
    original_signal: np.ndarray,
    filtered_signal: np.ndarray,
    t: np.ndarray,
    sampling_rate: float,
    fundamental_freq: float,
    harmonics_removed: List[int],
) -> Dict:
    """
    Perform a complete before-and-after comparison between original and filtered signals:
    - Peak & RMS voltages
    - Total Harmonic Distortion (THD) before & after
    - THD Reduction and percentage improvement
    - Harmonic spectra before & after
    - Automated engineering interpretation
    """
    # 1. Compute spectra
    orig_spectrum = compute_fourier_spectrum(original_signal, sampling_rate)
    filt_spectrum = compute_fourier_spectrum(filtered_signal, sampling_rate)

    # 2. Identify harmonics
    orig_harm_list, orig_harm_df = identify_harmonics(orig_spectrum, fundamental_freq)
    filt_harm_list, filt_harm_df = identify_harmonics(filt_spectrum, fundamental_freq)

    # 3. Calculate THD metrics
    thd_orig = calculate_thd_from_harmonics(orig_harm_list)
    thd_filt = calculate_thd_from_harmonics(filt_harm_list)

    # 4. Signal metrics
    orig_v_peak = float(np.max(np.abs(original_signal)))
    filt_v_peak = float(np.max(np.abs(filtered_signal)))
    orig_v_rms = float(np.sqrt(np.mean(original_signal**2)))
    filt_v_rms = float(np.sqrt(np.mean(filtered_signal**2)))

    # 5. THD reduction
    thd_initial = thd_orig["thd_percent"]
    thd_final = thd_filt["thd_percent"]
    delta_thd = thd_initial - thd_final

    if thd_initial > 0:
        percent_reduction = (delta_thd / thd_initial) * 100.0
    else:
        percent_reduction = 0.0

    # 6. Compliance & Engineering Interpretation
    interpretation = generate_engineering_interpretation(
        thd_initial=thd_initial,
        thd_final=thd_final,
        harmonics_removed=harmonics_removed,
        orig_v_rms=orig_v_rms,
        filt_v_rms=filt_v_rms,
        fundamental_freq=fundamental_freq,
    )

    return {
        "original_spectrum": orig_spectrum,
        "filtered_spectrum": filt_spectrum,
        "original_harmonics_list": orig_harm_list,
        "filtered_harmonics_list": filt_harm_list,
        "original_harmonics_df": orig_harm_df,
        "filtered_harmonics_df": filt_harm_df,
        "thd_original": thd_orig,
        "thd_filtered": thd_filt,
        "thd_initial": thd_initial,
        "thd_final": thd_final,
        "delta_thd": round(delta_thd, 2),
        "percent_reduction": round(percent_reduction, 2),
        "orig_v_peak": round(orig_v_peak, 4),
        "filt_v_peak": round(filt_v_peak, 4),
        "orig_v_rms": round(orig_v_rms, 4),
        "filt_v_rms": round(filt_v_rms, 4),
        "interpretation": interpretation,
    }


def generate_engineering_interpretation(
    thd_initial: float,
    thd_final: float,
    harmonics_removed: List[int],
    orig_v_rms: float,
    filt_v_rms: float,
    fundamental_freq: float,
) -> Dict[str, str]:
    """
    Generate an educational and industrial power-quality interpretation
    based on IEEE Standard 519-2022 and IEC 61000 limits.
    """
    harmonics_str = ", ".join([f"H{h}" for h in sorted(harmonics_removed)]) if harmonics_removed else "None"

    # Status before
    if thd_initial < 5.0:
        rating_before = "Clean (IEEE 519 Compliant)"
        color_before = "#00F5D4"  # teal/cyan
        status_note_before = "The original waveform already meets standard IEEE 519 limits (< 5.0%)."
    elif thd_initial <= 8.0:
        rating_before = "Moderate Distortion (Industrial Bus)"
        color_before = "#FFD166"  # amber
        status_note_before = "The signal exceeds residential/sensitive limits (5%) but complies with dedicated industrial buses (8%)."
    elif thd_initial <= 20.0:
        rating_before = "Severe Distortion"
        color_before = "#FF6B6B"  # red
        status_note_before = "Significant distortion from non-linear loads. Can cause motor overheating, transformer derating, and capacitor degradation."
    else:
        rating_before = "Critical Distortion"
        color_before = "#E63946"  # dark red
        status_note_before = "Extremely contaminated waveform (e.g. raw square wave or unmitigated 6-pulse bridge). Immediate filtering mandatory."

    # Status after
    if thd_final < 5.0:
        rating_after = "Clean (IEEE 519 Compliant)"
        color_after = "#00F5D4"
        compliance_after = "PASSED (< 5.0% THD)"
    elif thd_final <= 8.0:
        rating_after = "Marginal (Dedicated Bus Only)"
        color_after = "#FFD166"
        compliance_after = "PARTIAL (< 8.0% THD)"
    else:
        rating_after = "Distorted (Further Filtering Needed)"
        color_after = "#FF6B6B"
        compliance_after = "EXCEEDED (> 8.0% THD)"

    # Summary text
    delta = thd_initial - thd_final
    if harmonics_removed:
        if delta > 0:
            summary = (
                f"Suppression of harmonic order(s) [{harmonics_str}] successfully reduced Total Harmonic Distortion "
                f"from {thd_initial:.2f}% down to {thd_final:.2f}% (absolute decrease of {delta:.2f} percentage points). "
                f"The fundamental {fundamental_freq:.1f} Hz power carrier is preserved, and the filtered voltage waveform "
                f"recovers a much cleaner sinusoidal trajectory."
            )
        else:
            summary = (
                f"Harmonic removal attempted for [{harmonics_str}], but the selected harmonics had negligible amplitude "
                f"in the input signal. THD changed from {thd_initial:.2f}% to {thd_final:.2f}%."
            )
    else:
        summary = (
            f"No harmonic filters were active. The measured THD is {thd_initial:.2f}%. "
            f"Select harmonics such as H3, H5, or H7 above to observe simulated suppression."
        )

    technical_notes = (
        "Note on Real-world Systems: In software, frequency-domain zeroing provides ideal brick-wall suppression. "
        "In physical power systems, harmonic mitigation is accomplished using tuned passive LC traps, active power filters (APFs), "
        "or multi-pulse transformer phase-shifting (e.g., 12-pulse or 18-pulse rectifiers) which have finite Q-factors and insertion losses."
    )

    return {
        "rating_before": rating_before,
        "rating_after": rating_after,
        "color_before": color_before,
        "color_after": color_after,
        "compliance_after": compliance_after,
        "summary": summary,
        "status_note_before": status_note_before,
        "technical_notes": technical_notes,
    }
