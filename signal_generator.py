"""
Signal Generator Module
========================
Harmonic Analysis of Electrical Signals Using Fourier Series
Authors: 2nd-Year Electrical Engineering Team

This module provides mathematical synthesis of electrical signals:
1. Pure Sinusoidal Signals: v(t) = A1 * sin(2*pi*f0*t + phi1)
2. Square Wave: Exact bipolar square wave or finite odd-harmonic Fourier synthesis
3. Distorted Signals: Fundamental + multiple user-configured harmonics with phase offsets
4. Noise injection (Gaussian noise) to simulate real-world grid conditions
5. Calculation of signal metrics: Peak, RMS, Average, Crest Factor, Form Factor.
"""

import numpy as np
from typing import Dict, Tuple, Optional


def generate_time_vector(
    fundamental_freq: float = 50.0,
    duration: Optional[float] = None,
    num_cycles: Optional[int] = None,
    sampling_rate: Optional[int] = None,
    points_per_cycle: int = 200,
) -> Tuple[np.ndarray, float, int]:
    """
    Generate a precise time array for signal generation.
    Supports coherent sampling (exact integer number of cycles) to eliminate
    spectral leakage in FFT, or user-defined duration and sampling rate.

    Parameters:
        fundamental_freq: Fundamental frequency in Hz (default: 50 Hz)
        duration: Total signal duration in seconds (if specified)
        num_cycles: Number of cycles to generate (if duration not specified, default: 5)
        sampling_rate: Sampling frequency Fs in Hz (samples/second)
        points_per_cycle: Samples per fundamental cycle for coherent sampling (default: 200)

    Returns:
        t: 1D NumPy array of time samples [s]
        duration: Actual duration [s]
        sampling_rate: Actual sampling rate [Hz]
    """
    if fundamental_freq <= 0:
        fundamental_freq = 50.0

    if duration is not None and duration > 0:
        # User defined duration
        if sampling_rate is None or sampling_rate <= 0:
            sampling_rate = max(10000, int(points_per_cycle * fundamental_freq))
        num_samples = int(np.round(duration * sampling_rate))
        t = np.linspace(0, duration, num_samples, endpoint=False)
    else:
        # Coherent cycle-based duration (minimizes FFT spectral leakage)
        if num_cycles is None or num_cycles <= 0:
            num_cycles = 5
        period = 1.0 / fundamental_freq
        duration = num_cycles * period
        if sampling_rate is None or sampling_rate <= 0:
            sampling_rate = int(round(points_per_cycle * fundamental_freq))
            num_samples = int(num_cycles * points_per_cycle)
        else:
            num_samples = max(16, int(np.round(duration * sampling_rate)))
            sampling_rate = int(round(num_samples / duration))
        t = np.linspace(0, duration, num_samples, endpoint=False)

    return t, duration, sampling_rate


def generate_sine_wave(
    t: np.ndarray,
    frequency: float = 50.0,
    amplitude: float = 1.0,
    phase_deg: float = 0.0,
    dc_offset: float = 0.0,
    noise_std: float = 0.0,
) -> np.ndarray:
    """
    Generate a pure sinusoidal AC electrical signal:
    v(t) = V_dc + A * sin(2*pi*f*t + phi) + n(t)

    Parameters:
        t: Time array in seconds
        frequency: Fundamental frequency in Hz
        amplitude: Peak amplitude in Volts
        phase_deg: Phase shift in degrees
        dc_offset: Direct current (DC) component in Volts
        noise_std: Standard deviation of additive Gaussian noise (as fraction of amplitude)

    Returns:
        signal: NumPy array of instantaneous voltage values [V]
    """
    phi_rad = np.deg2rad(phase_deg)
    signal = dc_offset + amplitude * np.sin(2.0 * np.pi * frequency * t + phi_rad)
    if noise_std > 0:
        noise = np.random.normal(0, noise_std * amplitude, size=len(t))
        signal += noise
    return signal


def generate_square_wave(
    t: np.ndarray,
    frequency: float = 50.0,
    amplitude: float = 1.0,
    duty_cycle: float = 0.5,
    method: str = "fourier",
    num_harmonics: int = 25,
    noise_std: float = 0.0,
) -> np.ndarray:
    """
    Generate a square wave using either:
    1. 'fourier': Summation of odd harmonics demonstrating Fourier Series:
       v(t) = (4A/pi) * sum_{n=1,3,5,...} [ sin(2*pi*n*f*t) / n ]
       Reveals Gibbs phenomenon near sharp transitions!
    2. 'ideal': Exact rectangular pulse switching between +A and -A.

    Parameters:
        t: Time array in seconds
        frequency: Fundamental frequency in Hz
        amplitude: Peak amplitude in Volts
        duty_cycle: Duty cycle fraction (0.1 to 0.9, default 0.5 for symmetric)
        method: 'fourier' or 'ideal'
        num_harmonics: Number of odd harmonic components if method='fourier'
        noise_std: Standard deviation of additive Gaussian noise

    Returns:
        signal: NumPy array of instantaneous voltage values [V]
    """
    if method == "fourier":
        signal = np.zeros_like(t, dtype=np.float64)
        for k in range(1, 2 * num_harmonics, 2):
            signal += (1.0 / k) * np.sin(2.0 * np.pi * k * frequency * t)
        signal *= (4.0 * amplitude) / np.pi
    else:
        # Ideal bipolar square wave based on phase
        phase = (2.0 * np.pi * frequency * t) % (2.0 * np.pi)
        signal = np.where(phase < 2.0 * np.pi * duty_cycle, amplitude, -amplitude)

    if noise_std > 0:
        signal += np.random.normal(0, noise_std * amplitude, size=len(t))

    return signal


def generate_distorted_wave(
    t: np.ndarray,
    frequency: float = 50.0,
    amplitude: float = 1.0,
    harmonic_config: Optional[Dict[int, Dict[str, float]]] = None,
    dc_offset: float = 0.0,
    noise_std: float = 0.0,
) -> np.ndarray:
    """
    Generate a non-linear distorted electrical waveform:
    v(t) = V_dc + A1 * sin(2*pi*f0*t) + sum_{n} An * sin(2*pi*n*f0*t + phi_n) + n(t)

    Parameters:
        t: Time array in seconds
        frequency: Fundamental frequency in Hz (f0)
        amplitude: Peak amplitude of the fundamental (A1) in Volts
        harmonic_config: Dictionary mapping harmonic order n -> {'percent': relative_percent, 'phase': deg}
                         Example: {3: {'percent': 30.0, 'phase': 0.0},
                                   5: {'percent': 15.0, 'phase': 180.0},
                                   7: {'percent': 10.0, 'phase': 0.0}}
        dc_offset: Direct Current offset in Volts
        noise_std: Gaussian noise standard deviation fraction

    Returns:
        signal: NumPy array of instantaneous voltage values [V]
    """
    if harmonic_config is None:
        # Standard power system distortion benchmark (3rd, 5th, 7th)
        harmonic_config = {
            3: {"percent": 30.0, "phase": 0.0},
            5: {"percent": 15.0, "phase": 0.0},
            7: {"percent": 10.0, "phase": 0.0},
        }

    # Fundamental component (n = 1)
    signal = dc_offset + amplitude * np.sin(2.0 * np.pi * frequency * t)

    # Superposition of harmonic components
    for n, params in harmonic_config.items():
        if n <= 1:
            continue
        pct = params.get("percent", 0.0)
        phi_deg = params.get("phase", 0.0)
        if pct > 0:
            h_amp = amplitude * (pct / 100.0)
            h_freq = n * frequency
            h_phi = np.deg2rad(phi_deg)
            signal += h_amp * np.sin(2.0 * np.pi * h_freq * t + h_phi)

    if noise_std > 0:
        signal += np.random.normal(0, noise_std * amplitude, size=len(t))

    return signal


def compute_signal_metrics(signal: np.ndarray, t: np.ndarray) -> Dict[str, float]:
    """
    Compute essential electrical engineering measurements for any signal:
    - Peak Voltage (V_peak)
    - Peak-to-Peak Voltage (V_pp)
    - Root Mean Square Voltage (V_rms)
    - Direct Current Component (V_dc)
    - Average Rectified Voltage (V_avg)
    - Crest Factor (V_peak / V_rms)
    - Form Factor (V_rms / V_avg)

    Parameters:
        signal: 1D array of instantaneous voltages
        t: Corresponding time array

    Returns:
        metrics: Dictionary of calculated metrics
    """
    v_peak = float(np.max(np.abs(signal)))
    v_pp = float(np.max(signal) - np.min(signal))
    v_rms = float(np.sqrt(np.mean(signal**2)))
    v_dc = float(np.mean(signal))
    v_avg = float(np.mean(np.abs(signal)))
    crest_factor = float(v_peak / v_rms) if v_rms > 1e-12 else 0.0
    form_factor = float(v_rms / v_avg) if v_avg > 1e-12 else 0.0

    return {
        "v_peak": v_peak,
        "v_pp": v_pp,
        "v_rms": v_rms,
        "v_dc": v_dc,
        "v_avg": v_avg,
        "crest_factor": crest_factor,
        "form_factor": form_factor,
        "num_samples": len(signal),
    }


def get_distortion_presets() -> Dict[str, Dict]:
    """
    Provide realistic industry/college laboratory distortion presets
    for quick testing and demonstration during project presentation.
    """
    return {
        "Custom": {},
        "Standard Power Grid (IEC 61000-2-2 Class 2)": {
            3: {"percent": 5.0, "phase": 0.0},
            5: {"percent": 6.0, "phase": 180.0},
            7: {"percent": 5.0, "phase": 0.0},
            11: {"percent": 3.5, "phase": 0.0},
        },
        "Switch-Mode Power Supply (SMPS)": {
            3: {"percent": 35.0, "phase": 0.0},
            5: {"percent": 18.0, "phase": 180.0},
            7: {"percent": 10.0, "phase": 0.0},
            9: {"percent": 6.0, "phase": 180.0},
        },
        "Variable Frequency Drive (VFD 6-Pulse Converter)": {
            5: {"percent": 20.0, "phase": 180.0},
            7: {"percent": 14.0, "phase": 0.0},
            11: {"percent": 9.0, "phase": 180.0},
            13: {"percent": 7.0, "phase": 0.0},
        },
        "Saturated Transformer (Odd Triplen Harmonics)": {
            3: {"percent": 30.0, "phase": 90.0},
            5: {"percent": 12.0, "phase": 270.0},
            7: {"percent": 5.0, "phase": 90.0},
        },
        "LED Driver / Compact Fluorescent Lighting": {
            3: {"percent": 40.0, "phase": 0.0},
            5: {"percent": 25.0, "phase": 180.0},
            7: {"percent": 15.0, "phase": 0.0},
            9: {"percent": 8.0, "phase": 180.0},
        },
    }
