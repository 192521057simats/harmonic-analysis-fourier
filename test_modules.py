"""
Automated Verification Suite for Harmonic Analysis
===================================================
Tests mathematical precision, signal generation, FFT spectrum,
Fourier reconstruction, harmonic removal, THD calculation,
and report generation (CSV & PDF).
"""

import sys
import os

# Add local directory to python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from signal_generator import (
    generate_time_vector,
    generate_sine_wave,
    generate_square_wave,
    generate_distorted_wave,
    compute_signal_metrics,
)
from fourier_analysis import (
    compute_fourier_spectrum,
    identify_harmonics,
    reconstruct_signal_from_harmonics,
    compute_reconstruction_error,
)
from harmonic_filter import (
    calculate_thd_from_harmonics,
    remove_harmonics_fft,
    compare_signals,
)
from report_generator import (
    generate_csv_report,
    generate_pdf_report,
)


def test_pure_sine_mathematics():
    print("Testing 1: Pure Sine Wave...")
    f0 = 50.0
    amp = 10.0
    t, duration, Fs = generate_time_vector(fundamental_freq=f0, num_cycles=10, points_per_cycle=200)
    sig = generate_sine_wave(t, frequency=f0, amplitude=amp)

    metrics = compute_signal_metrics(sig, t)
    # Theoretical RMS = amp / sqrt(2) ≈ 7.071 V
    assert np.isclose(metrics["v_rms"], amp / np.sqrt(2.0), rtol=0.01), f"RMS mismatch: {metrics['v_rms']}"
    assert np.isclose(metrics["v_peak"], amp, rtol=0.01), f"Peak mismatch: {metrics['v_peak']}"

    # FFT Spectrum
    spectrum = compute_fourier_spectrum(sig, Fs)
    harm_list, harm_df = identify_harmonics(spectrum, configured_f0=f0)

    # Fundamental peak amplitude should equal 10.0 V
    fund_amp = harm_list[0]["peak_amplitude"]
    assert np.isclose(fund_amp, amp, rtol=0.02), f"FFT amplitude error: {fund_amp}"

    # Pure sine should have ~0% THD
    thd_res = calculate_thd_from_harmonics(harm_list)
    assert thd_res["thd_percent"] < 0.1, f"Expected near zero THD, got: {thd_res['thd_percent']}%"
    print(f"  [OK] Pure Sine: Amp = {fund_amp:.3f} V, RMS = {metrics['v_rms']:.3f} V, THD = {thd_res['thd_percent']} % (PASS)")


def test_distorted_wave_and_filtering():
    print("Testing 2: Distorted Wave & Harmonic Removal Filter...")
    f0 = 50.0
    amp = 1.0
    # Add H3=30%, H5=15%, H7=10% -> Exact theoretical THD = sqrt(0.3^2 + 0.15^2 + 0.1^2) = sqrt(0.1225) = 35.0%
    harmonic_config = {
        3: {"percent": 30.0, "phase": 0.0},
        5: {"percent": 15.0, "phase": 0.0},
        7: {"percent": 10.0, "phase": 0.0},
    }
    t, duration, Fs = generate_time_vector(fundamental_freq=f0, num_cycles=10, points_per_cycle=200)
    sig = generate_distorted_wave(t, frequency=f0, amplitude=amp, harmonic_config=harmonic_config)

    spectrum = compute_fourier_spectrum(sig, Fs)
    harm_list, _ = identify_harmonics(spectrum, configured_f0=f0)
    thd_orig = calculate_thd_from_harmonics(harm_list)

    expected_thd = np.sqrt(0.30**2 + 0.15**2 + 0.10**2) * 100.0  # 35.0%
    assert np.isclose(thd_orig["thd_percent"], expected_thd, atol=0.5), (
        f"Distorted THD expected {expected_thd:.2f}%, got {thd_orig['thd_percent']}%"
    )

    # Filter out 3rd harmonic
    filt_sig, _, stats = remove_harmonics_fft(sig, Fs, f0, harmonics_to_remove=[3])
    comp_res = compare_signals(sig, filt_sig, t, Fs, f0, harmonics_removed=[3])

    # Remaining harmonics are H5 (15%) and H7 (10%) -> Expected THD = sqrt(0.15^2 + 0.1^2) = sqrt(0.0325) = 18.03%
    expected_filt_thd = np.sqrt(0.15**2 + 0.10**2) * 100.0
    assert np.isclose(comp_res["thd_final"], expected_filt_thd, atol=0.5), (
        f"Filtered THD expected {expected_filt_thd:.2f}%, got {comp_res['thd_final']}%"
    )

    assert comp_res["delta_thd"] > 16.0, "Expected significant THD reduction"
    print(f"  [OK] Distorted: Initial THD = {comp_res['thd_initial']}%, Filtered (H3 removed) THD = {comp_res['thd_final']}%, Reduction = {comp_res['delta_thd']}% (PASS)")


def test_fourier_reconstruction():
    print("Testing 3: Fourier Series Reconstruction...")
    f0 = 60.0
    amp = 5.0
    t, duration, Fs = generate_time_vector(fundamental_freq=f0, num_cycles=5, points_per_cycle=200)
    sig = generate_square_wave(t, frequency=f0, amplitude=amp, method="fourier", num_harmonics=15)

    spectrum = compute_fourier_spectrum(sig, Fs)
    harm_list, harm_df = identify_harmonics(spectrum, configured_f0=f0, max_harmonic=15)

    # Reconstruct with odd harmonics
    recon_sig, _ = reconstruct_signal_from_harmonics(t, harm_list, selected_orders=[1, 3, 5, 7, 9, 11, 13, 15])
    err = compute_reconstruction_error(sig, recon_sig)

    assert err["r2_percent"] > 98.0, f"Reconstruction R2 fit too low: {err['r2_percent']}%"
    print(f"  [OK] Reconstruction: R2 Fit = {err['r2_percent']:.2f}%, RMSE = {err['rmse']:.4f} V (PASS)")


def test_reports_generation():
    print("Testing 4: Report Generation (CSV & PDF)...")
    f0 = 50.0
    amp = 2.0
    t, duration, Fs = generate_time_vector(fundamental_freq=f0, num_cycles=6)
    sig = generate_distorted_wave(t, frequency=f0, amplitude=amp)
    filt_sig, _, _ = remove_harmonics_fft(sig, Fs, f0, [3, 5])

    spectrum = compute_fourier_spectrum(sig, Fs)
    harm_list, harm_df = identify_harmonics(spectrum, configured_f0=f0)
    thd_comp = compare_signals(sig, filt_sig, t, Fs, f0, [3, 5])
    metrics = compute_signal_metrics(sig, t)

    config = {
        "signal_type": "Distorted Wave (H3+H5+H7)",
        "fundamental_freq": f0,
        "amplitude": amp,
        "sampling_rate": Fs,
        "duration": duration,
        "noise_percent": 0.0,
    }

    # CSV
    csv_str = generate_csv_report(config, metrics, harm_df, thd_comp, [3, 5])
    assert "ELECTRICAL SIGNAL ANALYZER" in csv_str
    assert "THD Before Filtering" in csv_str
    assert len(csv_str) > 200

    # PDF
    pdf_bytes = generate_pdf_report(
        signal_config=config,
        signal_metrics=metrics,
        harmonics_df=harm_df,
        harmonics_list=harm_list,
        thd_results=thd_comp,
        harmonics_removed=[3, 5],
        t=t,
        orig_signal=sig,
        filt_signal=filt_sig,
        spectrum=spectrum,
    )
    assert pdf_bytes.startswith(b"%PDF"), "Generated output is not a valid PDF file"
    assert len(pdf_bytes) > 10000, "PDF file size too small"
    print(f"  [OK] Reports: CSV ({len(csv_str)} chars) & PDF ({len(pdf_bytes)} bytes) generated successfully! (PASS)")


if __name__ == "__main__":
    test_pure_sine_mathematics()
    test_distorted_wave_and_filtering()
    test_fourier_reconstruction()
    test_reports_generation()
    print("\n>>> ALL MATHEMATICAL & COMPUTATIONAL TESTS PASSED PERFECTLY! <<<")
