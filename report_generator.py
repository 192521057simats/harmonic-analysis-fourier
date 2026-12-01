"""
Report Generator Module
========================
Harmonic Analysis of Electrical Signals Using Fourier Series
Authors: 2nd-Year Electrical Engineering Team

This module generates:
1. Comprehensive CSV Reports using Pandas
2. Academic & Engineering PDF Reports using ReportLab with embedded
   Matplotlib charts (Time-domain, FFT Spectrum, Harmonic Bar Chart)
   and IEEE 519 compliance assessment.
"""

import io
import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless figure rendering
import matplotlib.pyplot as plt

# ReportLab imports with graceful error handling
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image as RLImage,
        KeepTogether,
        HRFlowable,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def generate_csv_report(
    signal_config: dict,
    signal_metrics: dict,
    harmonics_df: pd.DataFrame,
    thd_results: dict,
    harmonics_removed: list,
) -> str:
    """
    Generate a comprehensive structured CSV report containing:
    1. Signal configuration & parameters
    2. Overall signal metrics (V_peak, V_rms, Crest Factor, etc.)
    3. THD & Power Quality Analysis (Before & After filtering)
    4. Full Harmonic Spectrum Table
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    csv_buffer = io.StringIO()

    # Section 1: Header & Metadata
    csv_buffer.write("# ============================================================\n")
    csv_buffer.write("# ELECTRICAL SIGNAL ANALYZER - HARMONIC ANALYSIS REPORT\n")
    csv_buffer.write("# Project: Harmonic Analysis of Electrical Signals Using Fourier Series\n")
    csv_buffer.write(f"# Generated: {timestamp}\n")
    csv_buffer.write("# Authors: 2nd-Year Electrical Engineering Team\n")
    csv_buffer.write("# ============================================================\n\n")

    # Section 2: Signal Configuration
    csv_buffer.write("# --- SIGNAL CONFIGURATION ---\n")
    csv_buffer.write(f"Signal Type,{signal_config.get('signal_type', 'N/A')}\n")
    csv_buffer.write(f"Fundamental Frequency (Hz),{signal_config.get('fundamental_freq', 'N/A')}\n")
    csv_buffer.write(f"Peak Amplitude (V),{signal_config.get('amplitude', 'N/A')}\n")
    csv_buffer.write(f"Sampling Frequency (Hz),{signal_config.get('sampling_rate', 'N/A')}\n")
    csv_buffer.write(f"Duration (s),{signal_config.get('duration', 'N/A')}\n")
    csv_buffer.write(f"Noise Level (%),{signal_config.get('noise_percent', 0.0)}\n\n")

    # Section 3: Electrical Measurements
    csv_buffer.write("# --- TIME-DOMAIN MEASUREMENTS ---\n")
    csv_buffer.write(f"Peak Voltage (V),{signal_metrics.get('v_peak', 'N/A')}\n")
    csv_buffer.write(f"RMS Voltage (V),{signal_metrics.get('v_rms', 'N/A')}\n")
    csv_buffer.write(f"Peak-to-Peak Voltage (V),{signal_metrics.get('v_pp', 'N/A')}\n")
    csv_buffer.write(f"DC Component (V),{signal_metrics.get('v_dc', 'N/A')}\n")
    csv_buffer.write(f"Crest Factor,{signal_metrics.get('crest_factor', 'N/A')}\n")
    csv_buffer.write(f"Form Factor,{signal_metrics.get('form_factor', 'N/A')}\n\n")

    # Section 4: Distortion & Filtering Metrics
    csv_buffer.write("# --- THD & FILTERING RESULTS ---\n")
    thd_init = thd_results.get("thd_initial", thd_results.get("thd_percent", 0.0))
    thd_fin = thd_results.get("thd_final", thd_init)
    delta_thd = thd_init - thd_fin
    pct_red = ((delta_thd / thd_init) * 100.0) if thd_init > 0 else 0.0

    csv_buffer.write(f"THD Before Filtering (%),{thd_init}\n")
    csv_buffer.write(f"THD After Filtering (%),{thd_fin}\n")
    csv_buffer.write(f"Absolute THD Reduction (%),{round(delta_thd, 2)}\n")
    csv_buffer.write(f"Relative Improvement (%),{round(pct_red, 2)}%\n")
    harm_str = "; ".join([f"H{h}" for h in harmonics_removed]) if harmonics_removed else "None"
    csv_buffer.write(f"Harmonics Removed,{harm_str}\n\n")

    # Section 5: Harmonic Spectrum Table
    csv_buffer.write("# --- HARMONIC DECOMPOSITION TABLE ---\n")
    harmonics_df.to_csv(csv_buffer, index=False)

    return csv_buffer.getvalue()


def _create_report_chart_image(
    t: np.ndarray,
    orig_signal: np.ndarray,
    filt_signal: np.ndarray = None,
    spectrum: dict = None,
    harmonics_list: list = None,
    fundamental_freq: float = 50.0,
) -> io.BytesIO:
    """
    Generate an elegant 3-panel engineering figure for PDF embedding:
    Panel 1: Time-domain waveform (Original vs Filtered)
    Panel 2: Frequency spectrum (FFT magnitude with peaks)
    Panel 3: Harmonic amplitude bar graph with IEEE 519 limit line
    """
    # High-contrast dark engineering theme matching UI
    bg_color = "#0F172A"       # Slate-900
    card_color = "#1E293B"     # Slate-800
    cyan_accent = "#00F5D4"
    amber_accent = "#F59E0B"
    text_color = "#E2E8F0"
    grid_color = "#334155"

    fig = plt.figure(figsize=(8.5, 6.0), dpi=200, facecolor=bg_color)

    # Plot 1: Time Domain Waveform (top half)
    ax1 = fig.add_subplot(2, 2, (1, 2), facecolor=card_color)
    t_ms = t * 1000.0
    # Show first 4 cycles max for clarity
    period_ms = (1.0 / fundamental_freq) * 1000.0
    max_t_ms = min(t_ms[-1], period_ms * 4.0) if period_ms > 0 else t_ms[-1]
    mask = t_ms <= max_t_ms

    ax1.plot(t_ms[mask], orig_signal[mask], color=amber_accent, linewidth=2.0, label="Original Waveform", alpha=0.9)
    if filt_signal is not None and not np.array_equal(orig_signal, filt_signal):
        ax1.plot(t_ms[mask], filt_signal[mask], color=cyan_accent, linewidth=2.0, linestyle="--", label="Filtered Waveform (Suppressed Harmonics)")
    ax1.set_title("Time-Domain Voltage Waveform v(t)", fontsize=11, color=text_color, fontweight="bold", pad=8)
    ax1.set_xlabel("Time (milliseconds)", fontsize=9, color=text_color)
    ax1.set_ylabel("Voltage (V)", fontsize=9, color=text_color)
    ax1.tick_params(colors=text_color, labelsize=8)
    ax1.grid(True, linestyle=":", alpha=0.6, color=grid_color)
    ax1.legend(loc="upper right", facecolor=card_color, edgecolor=grid_color, labelcolor=text_color, fontsize=8)

    # Plot 2: Frequency Spectrum (bottom left)
    ax2 = fig.add_subplot(2, 2, 3, facecolor=card_color)
    if spectrum is not None and len(spectrum.get("frequencies", [])) > 0:
        freqs = spectrum["frequencies"]
        amps = spectrum["amplitudes"]
        f_max = min(fundamental_freq * 12.0, freqs[-1])
        spec_mask = freqs <= f_max
        ax2.plot(freqs[spec_mask], amps[spec_mask], color=cyan_accent, linewidth=1.5)
        # Mark harmonic peaks
        if harmonics_list:
            for h in harmonics_list[:8]:
                if h["is_active"]:
                    ax2.plot(h["measured_frequency"], h["peak_amplitude"], "o", color="#EC4899", markersize=4)
                    ax2.annotate(
                        f"H{h['order']}",
                        (h["measured_frequency"], h["peak_amplitude"]),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=7,
                        color="#F472B6",
                        fontweight="bold",
                    )
    ax2.set_title("FFT Frequency Spectrum |V(f)|", fontsize=10, color=text_color, fontweight="bold", pad=8)
    ax2.set_xlabel("Frequency (Hz)", fontsize=9, color=text_color)
    ax2.set_ylabel("Peak Amplitude (V)", fontsize=9, color=text_color)
    ax2.tick_params(colors=text_color, labelsize=8)
    ax2.grid(True, linestyle=":", alpha=0.6, color=grid_color)

    # Plot 3: Harmonic Bar Chart (bottom right)
    ax3 = fig.add_subplot(2, 2, 4, facecolor=card_color)
    if harmonics_list:
        orders = [f"H{h['order']}" for h in harmonics_list[:10]]
        pcts = [h["relative_percent"] for h in harmonics_list[:10]]
        bar_colors = [cyan_accent if i == 0 else amber_accent for i in range(len(orders))]
        bars = ax3.bar(orders, pcts, color=bar_colors, width=0.55, edgecolor=bg_color, alpha=0.9)
        # Add IEEE 519 5% guideline line
        ax3.axhline(5.0, color="#EF4444", linestyle="--", linewidth=1.2, label="IEEE 519 Limit (5%)")
        ax3.set_title("Harmonic Content (% of Fundamental)", fontsize=10, color=text_color, fontweight="bold", pad=8)
        ax3.set_ylabel("Amplitude (%)", fontsize=9, color=text_color)
        ax3.tick_params(colors=text_color, labelsize=8)
        ax3.grid(True, linestyle=":", alpha=0.6, color=grid_color, axis="y")
        ax3.legend(loc="upper right", facecolor=card_color, edgecolor=grid_color, labelcolor=text_color, fontsize=7)

    plt.tight_layout()
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format="png", dpi=200, facecolor=bg_color, edgecolor="none")
    plt.close(fig)
    img_buffer.seek(0)
    return img_buffer


def generate_pdf_report(
    signal_config: dict,
    signal_metrics: dict,
    harmonics_df: pd.DataFrame,
    harmonics_list: list,
    thd_results: dict,
    harmonics_removed: list,
    t: np.ndarray,
    orig_signal: np.ndarray,
    filt_signal: np.ndarray = None,
    spectrum: dict = None,
) -> bytes:
    """
    Generate an academic-grade PDF report using ReportLab.
    """
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("ReportLab library is not installed or available.")

    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom ReportLab typography styles
    navy_dark = colors.HexColor("#0B132B")
    cyan_primary = colors.HexColor("#007791")
    text_dark = colors.HexColor("#1F2937")
    gray_muted = colors.HexColor("#4B5563")

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=navy_dark,
        spaceAfter=4,
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=cyan_primary,
        spaceAfter=12,
    )

    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=gray_muted,
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=navy_dark,
        spaceBefore=14,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=text_dark,
        spaceAfter=6,
    )

    story = []

    # Title & Header
    story.append(Paragraph("Harmonic Analysis of Electrical Signals", title_style))
    story.append(Paragraph("Fourier Series & Total Harmonic Distortion (THD) Engineering Report", subtitle_style))

    timestamp = datetime.datetime.now().strftime("%B %d, %Y - %H:%M:%S")
    meta_text = (
        f"<b>Course:</b> Applied Mathematics / Electrical Engineering &nbsp;|&nbsp; "
        f"<b>Team:</b> 2-Student College Project &nbsp;|&nbsp; <b>Date:</b> {timestamp}"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=cyan_primary, spaceBefore=0, spaceAfter=10))

    # Executive Summary
    thd_init = thd_results.get("thd_initial", thd_results.get("thd_percent", 0.0))
    thd_fin = thd_results.get("thd_final", thd_init)
    summary_p = (
        f"This laboratory analysis examines the frequency composition of a simulated <b>{signal_config.get('signal_type', 'AC')}</b> "
        f"operating at a fundamental carrier frequency of <b>{signal_config.get('fundamental_freq', 50)} Hz</b>. "
        f"Fast Fourier Transform (FFT) decomposition was executed to evaluate harmonic spectral purity and calculate "
        f"Total Harmonic Distortion according to IEEE Standard 519. "
        f"Initial measured THD is <b>{thd_init:.2f}%</b>"
    )
    if harmonics_removed:
        delta = thd_init - thd_fin
        summary_p += (
            f". Following selective frequency-domain suppression of harmonic order(s) "
            f"<b>{', '.join(['H' + str(h) for h in harmonics_removed])}</b>, residual THD decreased to <b>{thd_fin:.2f}%</b> "
            f"(reduction of <b>{delta:.2f} percentage points</b>)."
        )
    else:
        summary_p += "."
    story.append(Paragraph(summary_p, body_style))
    story.append(Spacer(1, 8))

    # Signal Configuration & Measurements Table
    story.append(Paragraph("1. System Configuration & Measurements", section_heading))
    param_data = [
        ["Parameter", "Value", "Metric", "Measured Value"],
        ["Signal Type", str(signal_config.get("signal_type")), "Peak Voltage (V_pk)", f"{signal_metrics.get('v_peak', 0.0):.4f} V"],
        ["Fundamental Freq (f₀)", f"{signal_config.get('fundamental_freq', 50)} Hz", "RMS Voltage (V_rms)", f"{signal_metrics.get('v_rms', 0.0):.4f} V"],
        ["Peak Amplitude (A₁)", f"{signal_config.get('amplitude', 1.0)} V", "Crest Factor (V_pk/V_rms)", f"{signal_metrics.get('crest_factor', 0.0):.3f}"],
        ["Sampling Rate (Fs)", f"{signal_config.get('sampling_rate', 10000)} Hz", "DC Component (V_dc)", f"{signal_metrics.get('v_dc', 0.0):.4f} V"],
        ["Duration (t)", f"{signal_config.get('duration', 0.06):.4f} s", "Initial THD (THD_F)", f"{thd_init:.2f}%"],
    ]
    t_params = Table(param_data, colWidths=[130, 130, 140, 140])
    t_params.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B132B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
    ]))
    story.append(t_params)
    story.append(Spacer(1, 10))

    # Embedded Waveform & Spectrum Charts
    story.append(Paragraph("2. Time-Domain & Frequency-Domain Visualizations", section_heading))
    chart_buffer = _create_report_chart_image(
        t=t,
        orig_signal=orig_signal,
        filt_signal=filt_signal,
        spectrum=spectrum,
        harmonics_list=harmonics_list,
        fundamental_freq=signal_config.get("fundamental_freq", 50.0),
    )
    chart_img = RLImage(chart_buffer, width=540, height=360)
    story.append(chart_img)
    story.append(Spacer(1, 10))

    # Harmonic Analysis Table
    story.append(Paragraph("3. Harmonic Decomposition Analysis (Fourier Series)", section_heading))
    table_rows = [["Harmonic", "Classification", "Frequency", "Peak (V)", "RMS (V)", "Rel. Amp (%)", "Phase (°)"]]
    for _, row in harmonics_df.head(10).iterrows():
        table_rows.append([
            str(row["Order (n)"]),
            str(row["Type"]),
            f"{row['Frequency (Hz)']:.1f} Hz",
            f"{row['Peak Voltage (V)']:.3f}",
            f"{row['RMS Voltage (V)']:.3f}",
            f"{row['Relative to Fundamental (%)']:.1f}%",
            f"{row['Phase (°)']:.1f}°",
        ])
    t_harm = Table(table_rows, colWidths=[65, 130, 80, 65, 65, 80, 55])
    t_harm.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F4F6")]),
    ]))
    story.append(t_harm)
    story.append(Spacer(1, 10))

    # Power Quality Compliance & Conclusion
    story.append(Paragraph("4. IEEE Standard 519 Power Quality Evaluation & Conclusion", section_heading))
    compliance_eval = (
        "<b>Standard IEEE 519-2022 Guidelines:</b> For voltage systems rated ≤ 1.0 kV, the total harmonic distortion "
        "voltage limit is <b>5.0%</b> at the Point of Common Coupling (PCC), with no individual harmonic exceeding 3.0%.<br/><br/>"
        f"• <b>Pre-Filtering Status:</b> THD = {thd_init:.2f}%. "
        f"{'Signal is COMPLIANT.' if thd_init <= 5.0 else 'Signal is NON-COMPLIANT due to excessive non-linear load harmonics.'}<br/>"
        f"• <b>Post-Filtering Status:</b> THD = {thd_fin:.2f}%. "
        f"{'Signal meets standard grid compliance.' if thd_fin <= 5.0 else 'Additional passive or active filtering stages recommended.'}<br/><br/>"
        "<b>Educational Takeaway:</b> Non-linear electrical equipment draws non-sinusoidal currents, injecting integer "
        "multiples of the fundamental frequency back into the power system. Triplen harmonics (3rd, 9th) add in the neutral "
        "conductor of balanced 3-phase systems, while 5th and 7th harmonics cause negative-sequence counter-torques in induction motors. "
        "Fourier Series analysis provides the fundamental mathematical framework enabling engineers to identify and eliminate "
        "these harmful spectral frequencies."
    )
    story.append(Paragraph(compliance_eval, body_style))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()
