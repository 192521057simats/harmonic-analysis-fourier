"""
Module 3: THD (Total Harmonic Distortion) Calculator
======================================================
This module calculates Total Harmonic Distortion of electrical signals:
- Computes THD percentage from harmonic components
- Provides interpretation of THD values
- Generates data for bar graph visualization

Authors: [Team Member 1], [Team Member 2]
"""

import numpy as np


def calculate_thd(harmonic_data):
    """
    Calculate Total Harmonic Distortion (THD).

    THD Formula:
                    sqrt(V2² + V3² + V4² + ... + Vn²)
        THD (%) = ────────────────────────────────────── × 100
                                V1

    Where:
        V1 = Amplitude of the fundamental (1st harmonic)
        V2, V3, ... = Amplitudes of higher harmonics

    Parameters:
        harmonic_data : List of harmonic dictionaries from fourier_analysis

    Returns:
        thd_percent       : THD as a percentage
        fundamental_amp   : Amplitude of the fundamental
        harmonic_rms      : RMS of the higher harmonics
    """
    if len(harmonic_data) == 0:
        return 0.0, 0.0, 0.0

    # Get the fundamental amplitude (1st harmonic)
    fundamental_amp = harmonic_data[0]["amplitude"]

    if fundamental_amp == 0:
        return 0.0, 0.0, 0.0

    # Calculate sum of squares of higher harmonics (2nd, 3rd, ...)
    sum_of_squares = 0.0
    for harmonic in harmonic_data[1:]:
        sum_of_squares += harmonic["amplitude"] ** 2

    # Calculate RMS of harmonics
    harmonic_rms = np.sqrt(sum_of_squares)

    # Calculate THD percentage
    thd_percent = (harmonic_rms / fundamental_amp) * 100.0

    return thd_percent, fundamental_amp, harmonic_rms


def interpret_thd(thd_percent):
    """
    Provide a simple interpretation of the THD value.

    THD Standards (general guidelines):
    - < 5%   : Excellent - Very clean signal
    - 5-10%  : Good - Acceptable for most applications
    - 10-20% : Fair - Noticeable distortion
    - 20-50% : Poor - Significant distortion
    - > 50%  : Very Poor - Heavily distorted signal

    Parameters:
        thd_percent : THD value as a percentage

    Returns:
        rating      : Quality rating string
        explanation : Detailed explanation string
        color       : Color code for display (green/orange/red)
    """
    if thd_percent < 5:
        rating = "Excellent"
        explanation = (
            "The signal is very clean with minimal harmonic distortion. "
            "This is ideal for sensitive electrical equipment and "
            "precision instruments."
        )
        color = "green"
    elif thd_percent < 10:
        rating = "Good"
        explanation = (
            "The signal has low harmonic distortion. "
            "This is acceptable for most electrical applications "
            "including motors and transformers."
        )
        color = "green"
    elif thd_percent < 20:
        rating = "Fair"
        explanation = (
            "The signal has noticeable harmonic distortion. "
            "This may cause some heating in electrical equipment "
            "and reduce efficiency."
        )
        color = "orange"
    elif thd_percent < 50:
        rating = "Poor"
        explanation = (
            "The signal has significant harmonic distortion. "
            "This can cause overheating, vibrations, and damage "
            "to electrical equipment. Filtering is recommended."
        )
        color = "red"
    else:
        rating = "Very Poor"
        explanation = (
            "The signal is heavily distorted with very high harmonics. "
            "This is unsuitable for most electrical applications "
            "and requires harmonic filtering or power conditioning."
        )
        color = "red"

    return rating, explanation, color


def get_bar_chart_data(harmonic_data):
    """
    Prepare data for the harmonic bar chart.

    Parameters:
        harmonic_data : List of harmonic dictionaries

    Returns:
        labels     : List of labels for each bar (e.g., "1st", "2nd", ...)
        amplitudes : List of amplitude values
        percentages: List of percentage values relative to fundamental
    """
    labels = []
    amplitudes = []
    percentages = []

    ordinal_suffixes = {1: "st", 2: "nd", 3: "rd"}

    for harmonic in harmonic_data:
        n = harmonic["number"]
        suffix = ordinal_suffixes.get(n, "th")
        labels.append(f"{n}{suffix}")
        amplitudes.append(harmonic["amplitude"])
        percentages.append(harmonic["percentage"])

    return labels, amplitudes, percentages
