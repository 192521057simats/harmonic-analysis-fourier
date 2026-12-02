"""
Harmonic Analysis of Electrical Signals Using Fourier Series
==============================================================
Main Streamlit Application Dashboard
Course: Applied Mathematics / Electrical Engineering (2nd Year Project)
Authors: Team Member 1 & Team Member 2

This application provides:
1. Home: Landing dashboard with live preview and key power metrics
2. Signal Generator: Comprehensive synthesis of Sine, Square, and Distorted waveforms
3. Fourier Analysis: Real FFT decomposition, peak detection, harmonic table, reconstruction
4. THD & Results: Harmonic removal simulator (IFFT notch), before/after comparison, multi-signal comparison mode
5. About Project: Interactive Learning Panel, formulas, and CSV/PDF report downloads
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure current module directory is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from signal_generator import (
    generate_time_vector,
    generate_sine_wave,
    generate_square_wave,
    generate_distorted_wave,
    compute_signal_metrics,
    get_distortion_presets,
)
from fourier_analysis import (
    compute_fourier_spectrum,
    identify_harmonics,
    reconstruct_signal_from_harmonics,
    compute_reconstruction_error,
    compute_trigonometric_fourier_coefficients,
)
from harmonic_filter import (
    calculate_thd_from_harmonics,
    remove_harmonics_fft,
    compare_signals,
)
from report_generator import (
    generate_csv_report,
    generate_pdf_report,
    REPORTLAB_AVAILABLE,
)

# ─────────────────────────────────────────────────────────────
# Streamlit Page Setup & Custom Dark Engineering Theme
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Electrical Signal Analyzer | Fourier Series",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Main Dark Engineering Palette */
:root {
    --bg-dark: #0A0F1D;
    --card-bg: #111C35;
    --card-border: rgba(0, 245, 212, 0.22);
    --cyan-accent: #00F5D4;
    --teal-glow: #00B4D8;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
}

/* Base Body Adjustments */
.stApp {
    background-color: #0A0F1D;
    color: #F8FAFC;
}

/* Ensure header & all widget labels stay readable even if theme config is absent */
header[data-testid="stHeader"] {
    background-color: #0A0F1D;
}
.stApp label, .stApp [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #E2E8F0 !important;
}

/* Sidebar Customization */
[data-testid="stSidebar"] {
    background-color: #0D1527;
    border-right: 1px solid rgba(0, 245, 212, 0.15);
}

/* Custom Metric Card */
.metric-container {
    background: linear-gradient(135deg, rgba(17, 28, 53, 0.95), rgba(13, 21, 39, 0.95));
    border: 1px solid rgba(0, 245, 212, 0.25);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.35);
    margin-bottom: 12px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.metric-container:hover {
    border-color: #00F5D4;
    transform: translateY(-2px);
}
.metric-title {
    font-size: 0.80rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 4px;
}
.metric-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #00F5D4;
    font-family: 'Consolas', 'Courier New', monospace;
}
.metric-sub {
    font-size: 0.78rem;
    color: #CBD5E1;
    margin-top: 4px;
}

/* Feature & Section Header Cards */
.section-banner {
    background: linear-gradient(90deg, #111C35 0%, #16254A 100%);
    border-left: 4px solid #00F5D4;
    padding: 14px 20px;
    border-radius: 6px;
    margin-bottom: 20px;
}
.section-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
}
.section-subtitle {
    font-size: 0.88rem;
    color: #94A3B8;
    margin-top: 4px;
}

/* Callout Box */
.info-card {
    background: rgba(17, 28, 53, 0.7);
    border-left: 3px solid #00B4D8;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0;
    color: #E2E8F0;
    font-size: 0.9rem;
}

/* Tab styling adjustments */
button[data-baseweb="tab"] {
    font-weight: 600;
    color: #94A3B8;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #00F5D4 !important;
}

/* Plotly chart container rounded corners */
.js-plotly-plot {
    border-radius: 8px;
    overflow: hidden;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────────────────────
def init_session_state():
    if "signal_type" not in st.session_state:
        st.session_state.signal_type = "Distorted Signal"
    if "fundamental_freq" not in st.session_state:
        st.session_state.fundamental_freq = 50.0
    if "amplitude" not in st.session_state:
        st.session_state.amplitude = 1.0
    if "duration" not in st.session_state:
        st.session_state.duration = 0.06  # 60 ms
    if "sampling_rate" not in st.session_state:
        st.session_state.sampling_rate = 10000
    if "noise_percent" not in st.session_state:
        st.session_state.noise_percent = 0.0
    if "harmonic_config" not in st.session_state:
        st.session_state.harmonic_config = {
            3: {"percent": 30.0, "phase": 0.0},
            5: {"percent": 15.0, "phase": 0.0},
            7: {"percent": 10.0, "phase": 0.0},
            9: {"percent": 5.0, "phase": 0.0},
            11: {"percent": 3.0, "phase": 0.0},
        }
    if "selected_filter_harmonics" not in st.session_state:
        st.session_state.selected_filter_harmonics = [3, 5]
    if "coherent_sampling" not in st.session_state:
        st.session_state.coherent_sampling = True
    if "last_preset" not in st.session_state:
        st.session_state.last_preset = "Custom"
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"

init_session_state()


# ─────────────────────────────────────────────────────────────
# Helper Function: Compute & Cache Core Signal Data
# ─────────────────────────────────────────────────────────────
def get_current_signal_data():
    """Generates the time vector, raw signal, spectrum, harmonics, and metrics."""
    f0 = st.session_state.fundamental_freq
    amp = st.session_state.amplitude
    dur = st.session_state.duration
    Fs = st.session_state.sampling_rate
    noise_std = st.session_state.noise_percent / 100.0
    sig_type = st.session_state.signal_type
    coherent = st.session_state.coherent_sampling

    # Generate time array (coherent integer cycles prevent FFT spectral leakage)
    if coherent:
        num_cycles = max(3, int(round(dur * f0)))
        t, actual_dur, actual_Fs = generate_time_vector(
            fundamental_freq=f0,
            duration=None,
            num_cycles=num_cycles,
            sampling_rate=Fs,
        )
    else:
        t, actual_dur, actual_Fs = generate_time_vector(
            fundamental_freq=f0,
            duration=dur,
            sampling_rate=Fs,
        )

    # Synthesize signal
    if sig_type == "Sine Wave":
        sig = generate_sine_wave(t, frequency=f0, amplitude=amp, noise_std=noise_std)
    elif sig_type == "Square Wave":
        sig = generate_square_wave(t, frequency=f0, amplitude=amp, method="fourier", num_harmonics=25, noise_std=noise_std)
    else:  # Distorted Signal
        sig = generate_distorted_wave(
            t, frequency=f0, amplitude=amp,
            harmonic_config=st.session_state.harmonic_config,
            noise_std=noise_std,
        )

    # Metrics
    metrics = compute_signal_metrics(sig, t)

    # FFT Spectrum & Harmonics
    spectrum = compute_fourier_spectrum(sig, actual_Fs)
    harmonics_list, harmonics_df = identify_harmonics(spectrum, configured_f0=f0, max_harmonic=15)
    trig_series = compute_trigonometric_fourier_coefficients(sig, t, fundamental_freq=f0, max_harmonic=15)
    thd_info = calculate_thd_from_harmonics(harmonics_list)

    return {
        "t": t,
        "signal": sig,
        "duration": actual_dur,
        "sampling_rate": actual_Fs,
        "metrics": metrics,
        "spectrum": spectrum,
        "harmonics_list": harmonics_list,
        "harmonics_df": harmonics_df,
        "trig_series": trig_series,
        "thd_info": thd_info,
    }


# ─────────────────────────────────────────────────────────────
# Plotly Chart Styling Helper (Deep Navy / Charcoal Theme)
# ─────────────────────────────────────────────────────────────
def apply_dark_plot_theme(fig, title: str, x_title: str, y_title: str):
    fig.update_layout(
        title=dict(text=title, font=dict(family="Arial, sans-serif", size=15, color="#F8FAFC")),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color="#94A3B8", size=12)),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#1E293B",
            zerolinecolor="#334155",
            showline=True,
            linecolor="#334155",
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#94A3B8", size=12)),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#1E293B",
            zerolinecolor="#334155",
            showline=True,
            linecolor="#334155",
        ),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#111C35",
        margin=dict(l=45, r=30, t=45, b=40),
        legend=dict(
            font=dict(color="#E2E8F0", size=11),
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor="#334155",
            borderwidth=1,
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#00F5D4"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Sidebar Navigation & Global Controls
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 12px 0 18px 0;">
        <span style="font-size: 2.5rem;">⚡</span>
        <h2 style="color: #00F5D4; margin: 4px 0 0 0; font-size: 1.35rem; font-weight: 700;">Signal Analyzer</h2>
        <p style="color: #94A3B8; font-size: 0.78rem; margin: 0;">Harmonic Analysis & Fourier Series</p>
    </div>
    """, unsafe_allow_html=True)

    page_selection = st.radio(
        "Navigation Menu",
        [
            "🏠 Home",
            "⚡ Signal Generator",
            "📊 Fourier Analysis",
            "🎯 THD & Results",
            "📚 About Project",
        ],
        index=0,
        label_visibility="collapsed",
    )
    st.session_state.active_page = page_selection.split(" ", 1)[1]

    st.markdown("---")
    st.markdown("<p style='font-size: 0.82rem; font-weight: 600; color: #00F5D4; margin-bottom: 6px;'>QUICK SIGNAL SETUP</p>", unsafe_allow_html=True)

    quick_sig_type = st.selectbox(
        "Waveform Type",
        ["Distorted Signal", "Sine Wave", "Square Wave"],
        index=["Distorted Signal", "Sine Wave", "Square Wave"].index(st.session_state.signal_type),
        key="quick_sig_select",
    )
    if quick_sig_type != st.session_state.signal_type:
        st.session_state.signal_type = quick_sig_type
        st.rerun()

    quick_freq = st.slider(
        "Frequency f₀ (Hz)",
        min_value=10.0,
        max_value=500.0,
        value=float(np.clip(st.session_state.fundamental_freq, 10.0, 500.0)),
        step=5.0,
        key="quick_freq_slider",
    )
    if quick_freq != st.session_state.fundamental_freq:
        st.session_state.fundamental_freq = quick_freq
        st.rerun()

    quick_amp = st.slider(
        "Peak Amplitude A₁ (V)",
        min_value=0.1,
        max_value=100.0,
        value=float(np.clip(st.session_state.amplitude, 0.1, 100.0)),
        step=0.5,
        key="quick_amp_slider",
    )
    if quick_amp != st.session_state.amplitude:
        st.session_state.amplitude = quick_amp
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style='background: rgba(0, 245, 212, 0.05); border: 1px solid rgba(0, 245, 212, 0.15); border-radius: 6px; padding: 10px; font-size: 0.75rem; color: #94A3B8;'>
        <b style='color: #00F5D4;'>College Project Info:</b><br/>
        2nd-Year Applied Mathematics / EE<br/>
        Fourier Series & THD Analysis<br/>
        IEEE Standard 519 Compliant
    </div>
    """, unsafe_allow_html=True)


# Compute current signal data with basic error handling
try:
    data = get_current_signal_data()
    t = data["t"]
    sig = data["signal"]
    metrics = data["metrics"]
    spectrum = data["spectrum"]
    harmonics_list = data["harmonics_list"]
    harmonics_df = data["harmonics_df"]
    trig_series = data["trig_series"]
    thd_info = data["thd_info"]
except Exception as err:
    st.error(f"Error processing electrical signal: {err}")
    st.stop()


# =============================================================
# PAGE 1: HOME
# =============================================================
if st.session_state.active_page == "Home":
    st.markdown("""
    <div class="section-banner">
        <h1 class="section-title">⚡ Electrical Signal Analyzer</h1>
        <p class="section-subtitle">Harmonic Analysis of Electrical Signals Using Fourier Series — Academic & Laboratory Workbench</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    Welcome to the **Electrical Signal Analyzer**. This interactive engineering platform simulates electrical power
    signals, decomposes distorted periodic waveforms into their constituent orthogonal harmonics via the **Fast Fourier Transform (FFT)**,
    evaluates **Total Harmonic Distortion (THD)** per IEEE Standard 519, and demonstrates digital **harmonic removal filtering**.
    """)

    # Top Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Fundamental Frequency (f₀)</div>
            <div class="metric-value">{st.session_state.fundamental_freq:.1f} <span style="font-size: 1rem; color: #94A3B8;">Hz</span></div>
            <div class="metric-sub">Period T = {(1.0/st.session_state.fundamental_freq*1000):.2f} ms</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Peak Voltage (V_pk)</div>
            <div class="metric-value">{metrics['v_peak']:.3f} <span style="font-size: 1rem; color: #94A3B8;">V</span></div>
            <div class="metric-sub">V_pp = {metrics['v_pp']:.3f} V</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">RMS Voltage (V_rms)</div>
            <div class="metric-value">{metrics['v_rms']:.3f} <span style="font-size: 1rem; color: #94A3B8;">V</span></div>
            <div class="metric-sub">Crest Factor = {metrics['crest_factor']:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        thd_val = thd_info['thd_percent']
        thd_color = "#00F5D4" if thd_val < 5.0 else ("#F59E0B" if thd_val <= 8.0 else "#EF4444")
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Total Harmonic Distortion</div>
            <div class="metric-value" style="color: {thd_color};">{thd_val:.2f} <span style="font-size: 1rem; color: #94A3B8;">%</span></div>
            <div class="metric-sub">{'IEEE 519 Compliant (< 5%)' if thd_val < 5.0 else 'Exceeds Grid Limit'}</div>
        </div>
        """, unsafe_allow_html=True)

    # Live Waveform Preview Chart
    st.markdown("### 📈 Live Waveform Preview")
    t_ms = t * 1000.0
    period_ms = (1.0 / st.session_state.fundamental_freq) * 1000.0
    cycles_to_show = 3.5
    preview_mask = t_ms <= (period_ms * cycles_to_show)

    fig_preview = go.Figure()
    fig_preview.add_trace(
        go.Scatter(
            x=t_ms[preview_mask],
            y=sig[preview_mask],
            mode="lines",
            line=dict(color="#00F5D4", width=2.5),
            name=f"{st.session_state.signal_type}",
            hovertemplate="Time: %{x:.2f} ms<br>Voltage: %{y:.3f} V<extra></extra>",
        )
    )
    apply_dark_plot_theme(
        fig_preview,
        title=f"Time-Domain Waveform: {st.session_state.signal_type} ({st.session_state.fundamental_freq} Hz, {st.session_state.amplitude} V Peak)",
        x_title="Time (milliseconds)",
        y_title="Instantaneous Voltage v(t) [Volts]",
    )
    st.plotly_chart(fig_preview, use_container_width=True)

    # Workflow Overview & Educational Insights
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### 🔄 Analysis Workflow Overview")
        st.markdown("""
        1. **Signal Synthesis (Signal Generator):** Construct pure sinusoidal, ideal square, or realistic non-linear distorted AC waveforms with customizable harmonic orders, phase shifts, and Gaussian noise.
        2. **FFT Spectral Decomposition (Fourier Analysis):** Convert time signals to the frequency spectrum, compute one-sided amplitudes, and automatically isolate integer harmonics ($f_n = n \cdot f_0$).
        3. **Fourier Series Waveform Reconstruction:** Rebuild waveforms component-by-component to verify the Fourier summation theorem and examine Gibbs ripples.
        4. **Harmonic Suppression & THD Evaluation (THD & Results):** Filter out unwanted harmonics using frequency-domain notch attenuation, assess THD reduction, and check IEEE 519 power quality standards.
        5. **Documentation & Reporting (About & Reports):** Export rigorous engineering CSV logs and formatted PDF reports with high-resolution vector charts.
        """)
    with c2:
        st.markdown("### 🔌 Why Harmonics Matter in Electrical Engineering")
        st.markdown("""
        In modern power systems, non-linear loads (rectifiers, switch-mode power supplies, variable frequency drives, LED ballasts) draw non-sinusoidal currents.
        
        - **Transformer & Motor Overheating:** Eddy current and hysteresis core losses increase proportionally to $f^2$, causing thermal degradation and premature insulation failure.
        - **Neutral Conductor Overload:** Triplen harmonics ($3^{\\text{rd}}, 9^{\\text{th}}, 15^{\\text{th}}$) are in-phase zero-sequence components that add constructively in the neutral wire, potentially exceeding 170% of phase current.
        - **Capacitor Bank Failure & System Resonance:** Power factor correction capacitor impedance decreases inversely with frequency ($X_C = 1 / 2\\pi f C$), causing harmonic current amplification.
        - **False Protective Tripping:** Distorted zero-crossings confuse microprocessor relays and metering units.
        """)


# =============================================================
# PAGE 2: SIGNAL GENERATOR
# =============================================================
elif st.session_state.active_page == "Signal Generator":
    st.markdown("""
    <div class="section-banner">
        <h1 class="section-title">⚡ Module 1: Signal Generator</h1>
        <p class="section-subtitle">Mathematical Waveform Synthesis with Harmonic Injection, Phase Angles, and Noise Emulation</p>
    </div>
    """, unsafe_allow_html=True)

    # Mathematical Formula Card
    st.markdown("""
    <div class="info-card">
        <b>Mathematical Representation:</b><br/>
        For an AC voltage signal with non-linear distortion, the Fourier Series representation is:
    </div>
    """, unsafe_allow_html=True)
    st.latex(r"v(t) = V_{\text{DC}} + A_1 \sin(2\pi f_0 t + \phi_1) + \sum_{n=2}^{N} A_n \sin(2\pi n f_0 t + \phi_n) + \mathcal{N}(0, \sigma^2)")

    # Controls Section
    with st.expander("🎛️ Configure Signal Parameters & Harmonic Presets", expanded=True):
        col_preset, col_type = st.columns(2)
        with col_preset:
            presets = get_distortion_presets()
            preset_names = list(presets.keys())
            preset_idx = preset_names.index(st.session_state.last_preset) if st.session_state.last_preset in preset_names else 0
            preset_choice = st.selectbox(
                "Load Engineering Preset",
                preset_names,
                index=preset_idx,
                help="Select pre-configured realistic power load distortion profiles.",
            )
            if preset_choice != st.session_state.last_preset:
                st.session_state.last_preset = preset_choice
                if preset_choice != "Custom" and presets[preset_choice]:
                    st.session_state.harmonic_config = {
                        k: v.copy() for k, v in presets[preset_choice].items()
                    }
                    st.session_state.signal_type = "Distorted Signal"
                    for order in [3, 5, 7, 9, 11]:
                        cfg = st.session_state.harmonic_config.get(order, {})
                        st.session_state[f"h_pct_{order}"] = float(cfg.get("percent", 0.0))
                        st.session_state[f"h_ph_{order}"] = float(cfg.get("phase", 0.0))
                    st.rerun()

        with col_type:
            sig_type_sel = st.selectbox(
                "Signal Type",
                ["Distorted Signal", "Sine Wave", "Square Wave"],
                index=["Distorted Signal", "Sine Wave", "Square Wave"].index(st.session_state.signal_type),
            )
            st.session_state.signal_type = sig_type_sel

        st.markdown("---")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.session_state.fundamental_freq = st.number_input(
                "Fundamental Frequency f₀ (Hz)",
                min_value=10.0, max_value=500.0,
                value=float(st.session_state.fundamental_freq), step=10.0,
            )
        with p2:
            st.session_state.amplitude = st.number_input(
                "Peak Amplitude A₁ (V)",
                min_value=0.1, max_value=100.0,
                value=float(st.session_state.amplitude), step=0.5,
            )
        with p3:
            dur_ms = st.number_input(
                "Display Duration (ms)",
                min_value=10.0, max_value=200.0,
                value=float(st.session_state.duration * 1000.0), step=10.0,
            )
            st.session_state.duration = dur_ms / 1000.0
        with p4:
            st.session_state.sampling_rate = st.selectbox(
                "Sampling Rate Fs (Hz)",
                [5000, 10000, 20000, 40000],
                index=[5000, 10000, 20000, 40000].index(st.session_state.sampling_rate) if st.session_state.sampling_rate in [5000, 10000, 20000, 40000] else 1,
            )

        st.session_state.coherent_sampling = st.checkbox(
            "Coherent Sampling (snap duration to exact integer cycles to prevent FFT spectral leakage)",
            value=bool(st.session_state.coherent_sampling),
            help="Recommended: adjusts window duration slightly so every frequency gives sharp FFT peaks.",
        )

        # Nyquist Check
        nyquist_limit = st.session_state.sampling_rate / 2.0
        max_harmonic_freq = st.session_state.fundamental_freq * 15.0
        if max_harmonic_freq >= nyquist_limit:
            st.warning(f"⚠️ Nyquist Warning: 15th harmonic ({max_harmonic_freq:.0f} Hz) is near or exceeds Nyquist frequency ({nyquist_limit:.0f} Hz). Increase sampling rate to avoid aliasing.")

        # Harmonic Content Controls (when Distorted Signal is selected)
        if st.session_state.signal_type == "Distorted Signal":
            st.markdown("#### 🔧 Individual Harmonic Components (Superposition)")
            st.caption("Adjust the percentage amplitude and phase offset for each harmonic order relative to the fundamental.")

            h_cols = st.columns(5)
            orders = [3, 5, 7, 9, 11]
            for i, order in enumerate(orders):
                with h_cols[i]:
                    current_pct = st.session_state.harmonic_config.get(order, {}).get("percent", 0.0)
                    current_ph = st.session_state.harmonic_config.get(order, {}).get("phase", 0.0)
                    new_pct = st.slider(f"H{order} ({order}f₀) %", 0.0, 100.0, float(current_pct), 2.5, key=f"h_pct_{order}")
                    new_ph = st.slider(f"H{order} Phase (°)", 0.0, 360.0, float(current_ph), 45.0, key=f"h_ph_{order}")
                    st.session_state.harmonic_config[order] = {"percent": new_pct, "phase": new_ph}

        # Optional Noise
        st.session_state.noise_percent = st.slider(
            "Additive Gaussian Noise Level (% of Fundamental)",
            min_value=0.0, max_value=20.0,
            value=float(st.session_state.noise_percent), step=0.5,
            help="Simulates sensor measurement noise or grid background interference.",
        )

    # Recompute with updated parameters
    try:
        data = get_current_signal_data()
        t = data["t"]
        sig = data["signal"]
        metrics = data["metrics"]
        thd_info = data["thd_info"]
    except Exception as err:
        st.error(f"Error generating signal: {err}")
        st.stop()

    # Measurements Row
    st.markdown("### 📊 Time-Domain Measurements")
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("V_peak", f"{metrics['v_peak']:.3f} V")
    with m2:
        st.metric("V_rms", f"{metrics['v_rms']:.3f} V")
    with m3:
        st.metric("V_pp", f"{metrics['v_pp']:.3f} V")
    with m4:
        st.metric("Crest Factor", f"{metrics['crest_factor']:.3f}")
    with m5:
        st.metric("Form Factor", f"{metrics['form_factor']:.3f}")

    # Interactive Waveform Plot
    t_ms = t * 1000.0
    fig_sig = go.Figure()
    fig_sig.add_trace(
        go.Scatter(
            x=t_ms,
            y=sig,
            mode="lines",
            line=dict(color="#00F5D4", width=2.2),
            name="Instantaneous Voltage v(t)",
            hovertemplate="Time: %{x:.2f} ms<br>Voltage: %{y:.3f} V<extra></extra>",
        )
    )
    # Add horizontal reference lines for +Vrms, -Vrms, and 0
    fig_sig.add_hline(y=metrics["v_rms"], line=dict(color="#F59E0B", dash="dash", width=1.2), annotation_text=f"+Vrms ({metrics['v_rms']:.2f}V)", annotation_font_color="#F59E0B")
    fig_sig.add_hline(y=-metrics["v_rms"], line=dict(color="#F59E0B", dash="dash", width=1.2), annotation_text=f"-Vrms ({-metrics['v_rms']:.2f}V)", annotation_font_color="#F59E0B")
    fig_sig.add_hline(y=0.0, line=dict(color="#334155", width=1.0))

    apply_dark_plot_theme(
        fig_sig,
        title=f"Time-Domain Waveform: {st.session_state.signal_type} [f₀ = {st.session_state.fundamental_freq} Hz, Fs = {st.session_state.sampling_rate} Hz]",
        x_title="Time (ms)",
        y_title="Voltage v(t) [V]",
    )
    st.plotly_chart(fig_sig, use_container_width=True)


# =============================================================
# PAGE 3: FOURIER ANALYSIS
# =============================================================
elif st.session_state.active_page == "Fourier Analysis":
    st.markdown("""
    <div class="section-banner">
        <h1 class="section-title">📊 Module 2: Fourier Analysis & Signal Reconstruction</h1>
        <p class="section-subtitle">Fast Fourier Transform (FFT), Spectral Peak Identification, and Fourier Series Synthesis</p>
    </div>
    """, unsafe_allow_html=True)

    tab_fft, tab_recon, tab_steps = st.tabs([
        "📈 Frequency Spectrum & Harmonic Peaks",
        "🔬 Fourier Series Reconstruction",
        "📐 Step-by-Step Fourier Solution (PPT)",
    ])

    with tab_fft:
        st.markdown("### A. One-Sided Frequency Spectrum |V(f)|")
        freqs = spectrum["frequencies"]
        amps = spectrum["amplitudes"]
        f0 = st.session_state.fundamental_freq

        # Limit plot frequency to 15 harmonics or Nyquist
        f_max = min(f0 * 16.0, freqs[-1])
        spec_mask = freqs <= f_max

        fig_spec = go.Figure()
        # Full FFT spectrum line
        fig_spec.add_trace(
            go.Scatter(
                x=freqs[spec_mask],
                y=amps[spec_mask],
                mode="lines",
                line=dict(color="#00B4D8", width=1.8),
                name="FFT Magnitude Spectrum",
                hovertemplate="Frequency: %{x:.1f} Hz<br>Peak Amp: %{y:.3f} V<extra></extra>",
            )
        )

        # Highlight detected harmonics
        active_harms = [h for h in harmonics_list if h["is_active"]]
        if active_harms:
            h_freqs = [h["measured_frequency"] for h in active_harms]
            h_amps = [h["peak_amplitude"] for h in active_harms]
            h_labels = [f"H{h['order']} ({h['relative_percent']:.1f}%)" for h in active_harms]

            fig_spec.add_trace(
                go.Scatter(
                    x=h_freqs,
                    y=h_amps,
                    mode="markers+text",
                    marker=dict(size=9, color="#EC4899", symbol="circle", line=dict(color="#FFFFFF", width=1.5)),
                    text=h_labels,
                    textposition="top center",
                    textfont=dict(color="#F472B6", size=10, family="Consolas"),
                    name="Identified Harmonics",
                    hovertemplate="Harmonic: %{text}<br>Freq: %{x:.1f} Hz<br>Amp: %{y:.3f} V<extra></extra>",
                )
            )

        apply_dark_plot_theme(
            fig_spec,
            title="Fast Fourier Transform (FFT) Amplitude Spectrum with Harmonic Peak Tracking",
            x_title="Frequency (Hz)",
            y_title="Peak Voltage Amplitude [V]",
        )
        st.plotly_chart(fig_spec, use_container_width=True)

        st.markdown("### B. Harmonic Analysis Table ($a_n, b_n, C_n$ & Parity Filter)")
        parity_filter = st.radio(
            "Filter Harmonics by Parity",
            ["All Harmonics (H1–H15)", "Odd Harmonics Only (H1, H3, H5, H7...)", "Even Harmonics Only (H2, H4, H6...)"],
            horizontal=True,
            key="fft_parity_filter",
        )

        # Merge trigonometric Fourier coefficients (an, bn, Cn) into the table
        trig_map = {c["order"]: c for c in trig_series.get("coefficients", [])}
        enriched_df = harmonics_df.copy()
        enriched_df["aₙ (Cos, V)"] = [
            round(trig_map.get(int(row["Order (n)"][1:]), {}).get("a_n", 0.0), 4)
            for _, row in enriched_df.iterrows()
        ]
        enriched_df["bₙ (Sin, V)"] = [
            round(trig_map.get(int(row["Order (n)"][1:]), {}).get("b_n", 0.0), 4)
            for _, row in enriched_df.iterrows()
        ]
        enriched_df["Cₙ = √(aₙ²+bₙ²) (V)"] = [
            round(trig_map.get(int(row["Order (n)"][1:]), {}).get("C_n", 0.0), 4)
            for _, row in enriched_df.iterrows()
        ]

        if "Odd Harmonics Only" in parity_filter:
            enriched_df = enriched_df[
                enriched_df["Order (n)"].apply(lambda x: int(x[1:]) % 2 != 0)
            ]
        elif "Even Harmonics Only" in parity_filter:
            enriched_df = enriched_df[
                enriched_df["Order (n)"].apply(lambda x: int(x[1:]) % 2 == 0)
            ]

        st.caption("Includes trigonometric Fourier Series coefficients ($a_n$, $b_n$, $C_n$) alongside FFT peak, RMS, and phase angles.")
        st.dataframe(
            enriched_df,
            use_container_width=True,
            hide_index=True,
        )

    with tab_recon:
        st.markdown("### C. Fourier Series Waveform Synthesis")
        st.markdown("""
        According to Fourier theorem, any periodic electrical waveform can be synthesized as the infinite sum
        of orthogonal sinusoids. Here, we can observe how selectively combining harmonics reconstructs the shape!
        """)

        active_orders = [h["order"] for h in harmonics_list if h["is_active"]]
        recon_mode = st.radio(
            "Reconstruction Mode",
            [
                "Fundamental Only (H1)",
                "Fundamental + 3rd Harmonic (H1 + H3)",
                "Fundamental + Odd Harmonics (H1, H3, H5, H7...)",
                "All Detected Harmonics",
                "Custom Selection",
            ],
            index=3,
            horizontal=True,
        )

        if recon_mode == "Fundamental Only (H1)":
            selected_orders = [1]
        elif recon_mode == "Fundamental + 3rd Harmonic (H1 + H3)":
            selected_orders = [1, 3]
        elif recon_mode == "Fundamental + Odd Harmonics (H1, H3, H5, H7...)":
            selected_orders = [h["order"] for h in harmonics_list if h["order"] % 2 != 0]
        elif recon_mode == "All Detected Harmonics":
            selected_orders = active_orders
        else:
            selected_orders = st.multiselect(
                "Select Harmonic Orders to Include",
                [h["order"] for h in harmonics_list],
                default=[1, 3, 5],
            )

        # Synthesize signal
        recon_signal, traces = reconstruct_signal_from_harmonics(
            t, harmonics_list, selected_orders=selected_orders, dc_offset=metrics["v_dc"]
        )
        err_metrics = compute_reconstruction_error(sig, recon_signal)

        # Fit Metric Cards
        f1, f2, f3 = st.columns(3)
        with f1:
            st.metric("Fourier Fit (R² Score)", f"{err_metrics['r2_percent']:.2f} %")
        with f2:
            st.metric("Root Mean Square Error", f"{err_metrics['rmse']:.4f} V")
        with f3:
            st.metric("Max Residual Error", f"{err_metrics['max_error']:.4f} V")

        # Overlay Chart
        t_ms = t * 1000.0
        period_ms = (1.0 / st.session_state.fundamental_freq) * 1000.0
        recon_mask = t_ms <= (period_ms * 3.5)

        fig_recon = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.7, 0.3],
            subplot_titles=("Signal Reconstruction vs Original Waveform", "Residual Error: e(t) = v_orig(t) - v_recon(t)"),
        )

        fig_recon.add_trace(
            go.Scatter(x=t_ms[recon_mask], y=sig[recon_mask], mode="lines", line=dict(color="#F59E0B", width=2.0), name="Original Signal"),
            row=1, col=1,
        )
        fig_recon.add_trace(
            go.Scatter(x=t_ms[recon_mask], y=recon_signal[recon_mask], mode="lines", line=dict(color="#00F5D4", width=2.0, dash="dash"), name=f"Reconstructed ({len(selected_orders)} components)"),
            row=1, col=1,
        )
        fig_recon.add_trace(
            go.Scatter(x=t_ms[recon_mask], y=err_metrics["error_signal"][recon_mask], mode="lines", line=dict(color="#EF4444", width=1.5), name="Residual Error e(t)"),
            row=2, col=1,
        )

        fig_recon.update_layout(
            paper_bgcolor="#0F172A",
            plot_bgcolor="#111C35",
            font=dict(color="#E2E8F0"),
            margin=dict(l=45, r=30, t=45, b=40),
            legend=dict(bgcolor="rgba(15, 23, 42, 0.8)", bordercolor="#334155", font=dict(color="#E2E8F0")),
        )
        fig_recon.update_xaxes(title_text="Time (ms)", row=2, col=1, gridcolor="#1E293B", tickfont=dict(color="#94A3B8"))
        fig_recon.update_xaxes(gridcolor="#1E293B", tickfont=dict(color="#94A3B8"), row=1, col=1)
        fig_recon.update_yaxes(title_text="Voltage [V]", row=1, col=1, gridcolor="#1E293B", tickfont=dict(color="#94A3B8"))
        fig_recon.update_yaxes(title_text="Error [V]", row=2, col=1, gridcolor="#1E293B", tickfont=dict(color="#94A3B8"))

        st.plotly_chart(fig_recon, use_container_width=True)

    with tab_steps:
        st.markdown("### 📐 Step-by-Step Fourier Series Solution & Odd Harmonics")
        st.caption("Matches the standard Applied Mathematics analytical & numerical procedure.")

        if st.button("⚡ Load PPT Square Wave Example (100 V, 50 Hz)", key="btn_load_ppt_sq"):
            st.session_state.signal_type = "Square Wave"
            st.session_state.fundamental_freq = 50.0
            st.session_state.amplitude = 100.0
            st.session_state.noise_percent = 0.0
            st.session_state.coherent_sampling = True
            st.rerun()

        f0_s = st.session_state.fundamental_freq
        vm_s = st.session_state.amplitude
        omega0 = trig_series.get("omega0", 2.0 * np.pi * f0_s)
        dc_val = trig_series.get("dc_offset", 0.0)
        coeffs = trig_series.get("coefficients", [])
        odd_coeffs = [c for c in coeffs if c["order"] % 2 != 0]
        even_coeffs = [c for c in coeffs if c["order"] % 2 == 0]

        st.markdown("#### Step 1: Identify Signal & Angular Frequency ($\omega_0$)")
        s1a, s1b, s1c, s1d = st.columns(4)
        with s1a:
            st.metric("Signal Type", st.session_state.signal_type)
        with s1b:
            st.metric("Fundamental Freq (f₀)", f"{f0_s:.1f} Hz")
        with s1c:
            st.metric("Peak Amplitude (Vₘ)", f"{vm_s:.2f} V")
        with s1d:
            st.metric("Angular Freq (ω₀ = 2πf₀)", f"{omega0:.2f} rad/s")

        st.markdown("#### Step 2: Trigonometric Fourier Series Representation")
        st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{\infty} \left[ a_n \cos(n\omega_0 t) + b_n \sin(n\omega_0 t) \right], \quad C_n = \sqrt{a_n^2 + b_n^2}")
        terms = []
        for c in coeffs[:7]:
            if c["C_n"] > 0.01 * max(vm_s, 1.0):
                if abs(c["b_n"]) >= abs(c["a_n"]):
                    terms.append(f"{c['b_n']:.2f}\\sin({c['omega_n']:.2f}t)")
                else:
                    terms.append(f"{c['a_n']:.2f}\\cos({c['omega_n']:.2f}t)")
        series_preview = " + ".join(terms) if terms else "0"
        st.latex(rf"v(t) \approx {dc_val:.2f} + {series_preview} + \dots")

        st.markdown("#### Step 3: Odd Harmonics Calculation ($n = 1, 3, 5, 7, \dots$)")
        if st.session_state.signal_type == "Square Wave":
            st.info(
                f"For an ideal symmetrical **Square Wave** ($V_m = {vm_s:.2f}\\text{{ V}}$), "
                f"even harmonics are zero and odd harmonics follow $C_n = \\frac{{4V_m}}{{n\\pi}}$."
            )

        odd_cols = st.columns(min(5, len(odd_coeffs)))
        for idx, c in enumerate(odd_coeffs[:5]):
            with odd_cols[idx]:
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-title">H{c['order']} ({c['frequency']:.0f} Hz)</div>
                    <div class="metric-value">{c['C_n']:.2f} <span style="font-size: 0.9rem; color: #94A3B8;">V</span></div>
                    <div class="metric-sub">a={c['a_n']:.2f}, b={c['b_n']:.2f}</div>
                </div>
                """, unsafe_allow_html=True)

        odd_rows = []
        for c in odd_coeffs:
            row_dict = {
                "Odd Harmonic": f"H{c['order']}",
                "Frequency (Hz)": round(c["frequency"], 2),
                "ωₙ (rad/s)": round(c["omega_n"], 2),
                "aₙ (Cos, V)": round(c["a_n"], 4),
                "bₙ (Sin, V)": round(c["b_n"], 4),
                "Amplitude Cₙ (V)": round(c["C_n"], 4),
            }
            if st.session_state.signal_type == "Square Wave":
                row_dict["Theoretical 4Vₘ/(nπ) (V)"] = round((4.0 * vm_s) / (c["order"] * np.pi), 4)
            odd_rows.append(row_dict)
        st.dataframe(pd.DataFrame(odd_rows), use_container_width=True, hide_index=True)

        max_even = max([c["C_n"] for c in even_coeffs], default=0.0)
        st.caption(f"Maximum Even Harmonic Amplitude (H2, H4, H6...): {max_even:.4f} V")

        st.markdown("#### Step 4: Total Harmonic Distortion (Odd vs. Even Breakdown)")
        t1, t2, t3 = st.columns(3)
        with t1:
            st.metric("Odd-Harmonic THD", f"{thd_info.get('odd_thd_percent', 0.0):.2f} %")
        with t2:
            st.metric("Even-Harmonic THD", f"{thd_info.get('even_thd_percent', 0.0):.2f} %")
        with t3:
            st.metric("Total THD (Measured)", f"{thd_info.get('thd_percent', 0.0):.2f} %")
        if st.session_state.signal_type == "Square Wave":
            st.latex(r"\text{Ideal Square Wave (All } \infty \text{ Odd Harmonics): } \text{THD} = \sqrt{\frac{\pi^2}{8} - 1} \times 100\% \approx 48.34\%")


# =============================================================
# PAGE 4: THD & RESULTS (HARMONIC REMOVAL SIMULATOR)
# =============================================================
elif st.session_state.active_page == "THD & Results":
    st.markdown("""
    <div class="section-banner">
        <h1 class="section-title">🎯 Module 3: THD & Harmonic Removal Simulator</h1>
        <p class="section-subtitle">Frequency-Domain Notch Suppression, Inverse FFT Reconstruction, and IEEE 519 Grid Evaluation</p>
    </div>
    """, unsafe_allow_html=True)

    tab_filter, tab_compare = st.tabs(["🎛️ Harmonic Removal Simulator", "⚖️ Multi-Signal Comparison Mode"])

    with tab_filter:
        st.markdown("### 1. Interactive Harmonic Suppression (Filter Simulation)")
        st.markdown("""
        Select the unwanted harmonic orders below. The simulator applies a frequency-domain notch filter
        at both positive and negative frequencies, then performs an **Inverse Fast Fourier Transform (IFFT)**
        to reconstruct the cleaned time-domain waveform.
        """)

        col_opts1, col_opts2 = st.columns([2, 1])
        with col_opts1:
            st.session_state.selected_filter_harmonics = st.multiselect(
                "Select Harmonic Orders to Remove / Suppress",
                options=[3, 5, 7, 9, 11, 13, 15],
                default=st.session_state.selected_filter_harmonics,
                help="Choose specific harmonics to attenuate. Fundamental (H1) is permanently protected.",
            )
        with col_opts2:
            atten_pct = st.slider(
                "Filter Attenuation Depth (%)",
                min_value=50, max_value=100, value=100, step=5,
                help="100% = ideal brick-wall suppression (zero gain).",
            )
            atten_factor = atten_pct / 100.0

        # Execute Filtering & Comparison
        filt_signal, _, filter_stats = remove_harmonics_fft(
            sig,
            sampling_rate=st.session_state.sampling_rate,
            fundamental_freq=st.session_state.fundamental_freq,
            harmonics_to_remove=st.session_state.selected_filter_harmonics,
            attenuation_factor=atten_factor,
        )

        comparison = compare_signals(
            original_signal=sig,
            filtered_signal=filt_signal,
            t=t,
            sampling_rate=st.session_state.sampling_rate,
            fundamental_freq=st.session_state.fundamental_freq,
            harmonics_removed=st.session_state.selected_filter_harmonics,
        )

        # Before & After Metric Cards
        st.markdown("### 2. Before-and-After Performance Metrics")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            thd_b = comparison["thd_initial"]
            col_b = "#00F5D4" if thd_b < 5.0 else ("#F59E0B" if thd_b <= 8.0 else "#EF4444")
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title">THD Before Filtering</div>
                <div class="metric-value" style="color: {col_b};">{thd_b:.2f} %</div>
                <div class="metric-sub">{comparison['interpretation']['rating_before']}</div>
            </div>
            """, unsafe_allow_html=True)
        with b2:
            thd_a = comparison["thd_final"]
            col_a = "#00F5D4" if thd_a < 5.0 else ("#F59E0B" if thd_a <= 8.0 else "#EF4444")
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title">THD After Filtering</div>
                <div class="metric-value" style="color: {col_a};">{thd_a:.2f} %</div>
                <div class="metric-sub">{comparison['interpretation']['rating_after']}</div>
            </div>
            """, unsafe_allow_html=True)
        with b3:
            delta_val = comparison["delta_thd"]
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title">Absolute THD Reduction</div>
                <div class="metric-value" style="color: #00F5D4;">-{delta_val:.2f} %</div>
                <div class="metric-sub">Points decrease</div>
            </div>
            """, unsafe_allow_html=True)
        with b4:
            pct_imp = comparison["percent_reduction"]
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title">Relative Improvement</div>
                <div class="metric-value" style="color: #00F5D4;">{pct_imp:.1f} %</div>
                <div class="metric-sub">{comparison['interpretation']['compliance_after']}</div>
            </div>
            """, unsafe_allow_html=True)

        # Before vs After Charts
        st.markdown("### 3. Visual Before-and-After Comparison")
        t_ms = t * 1000.0
        period_ms = (1.0 / st.session_state.fundamental_freq) * 1000.0
        mask_comp = t_ms <= (period_ms * 3.5)

        c_col1, c_col2 = st.columns(2)
        with c_col1:
            fig_time_comp = go.Figure()
            fig_time_comp.add_trace(
                go.Scatter(x=t_ms[mask_comp], y=sig[mask_comp], mode="lines", line=dict(color="#F59E0B", width=2.0), name="Original v(t)")
            )
            fig_time_comp.add_trace(
                go.Scatter(x=t_ms[mask_comp], y=filt_signal[mask_comp], mode="lines", line=dict(color="#00F5D4", width=2.2, dash="dash"), name="Filtered v_filt(t)")
            )
            apply_dark_plot_theme(
                fig_time_comp,
                title="Time-Domain Waveforms (Original vs Filtered)",
                x_title="Time (ms)",
                y_title="Instantaneous Voltage [V]",
            )
            st.plotly_chart(fig_time_comp, use_container_width=True)

        with c_col2:
            fig_freq_comp = go.Figure()
            f_arr = comparison["original_spectrum"]["frequencies"]
            f_max_c = min(st.session_state.fundamental_freq * 14.0, f_arr[-1])
            f_mask = f_arr <= f_max_c

            fig_freq_comp.add_trace(
                go.Scatter(
                    x=f_arr[f_mask],
                    y=comparison["original_spectrum"]["amplitudes"][f_mask],
                    mode="lines",
                    line=dict(color="#F59E0B", width=1.6),
                    name="Original Spectrum",
                )
            )
            fig_freq_comp.add_trace(
                go.Scatter(
                    x=f_arr[f_mask],
                    y=comparison["filtered_spectrum"]["amplitudes"][f_mask],
                    mode="lines",
                    line=dict(color="#00F5D4", width=2.0),
                    name="Filtered Spectrum",
                )
            )
            apply_dark_plot_theme(
                fig_freq_comp,
                title="Frequency Spectra |V(f)| (Original vs Filtered)",
                x_title="Frequency (Hz)",
                y_title="Peak Amplitude [V]",
            )
            st.plotly_chart(fig_freq_comp, use_container_width=True)

        # Harmonic Components Bar Graph (Original vs Filtered)
        st.markdown("### 4. Harmonic Components Bar Graph")
        orig_h_list = comparison["original_harmonics_list"][:10]
        filt_h_list = comparison["filtered_harmonics_list"][:10]
        bar_orders = [f"H{h['order']} ({h['target_frequency']:.0f} Hz)" for h in orig_h_list]
        bar_orig_pcts = [h["relative_percent"] for h in orig_h_list]
        bar_filt_pcts = [h["relative_percent"] for h in filt_h_list]

        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=bar_orders,
                y=bar_orig_pcts,
                name="Original Harmonics (%)",
                marker_color="#F59E0B",
                hovertemplate="%{x}<br>Original: %{y:.2f}%<extra></extra>",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                x=bar_orders,
                y=bar_filt_pcts,
                name="Filtered Harmonics (%)",
                marker_color="#00F5D4",
                hovertemplate="%{x}<br>Filtered: %{y:.2f}%<extra></extra>",
            )
        )
        fig_bar.add_hline(
            y=3.0,
            line=dict(color="#EF4444", dash="dash", width=1.5),
            annotation_text="IEEE 519 Individual Harmonic Limit (3%)",
            annotation_font_color="#EF4444",
        )
        fig_bar.update_layout(barmode="group")
        apply_dark_plot_theme(
            fig_bar,
            title="Harmonic Components (% of Fundamental) — Before vs. After Filtering",
            x_title="Harmonic Order & Frequency",
            y_title="Relative Amplitude (% of H1)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Engineering Interpretation Callout
        st.markdown("### 5. Automated Engineering Interpretation")
        st.markdown(f"""
        <div class="info-card">
            <h4 style="color: #00F5D4; margin: 0 0 6px 0;">Laboratory Analysis Findings</h4>
            <p>{comparison['interpretation']['summary']}</p>
            <p style="font-size: 0.82rem; color: #94A3B8; margin-bottom: 0;"><b>Practical Engineering Context:</b> {comparison['interpretation']['technical_notes']}</p>
        </div>
        """, unsafe_allow_html=True)

    with tab_compare:
        st.markdown("### ⚖️ Multi-Signal Comparison Mode")
        st.markdown("""
        Compare the three standard test waveforms under identical fundamental frequency ($f_0$) and amplitude ($A_1$) settings:
        1. **Pure Sine Wave:** The baseline ideal grid voltage (single frequency, zero harmonic distortion).
        2. **Square Wave:** Symmetrical digital/inverter switching signal containing infinite odd harmonics ($1/n$ falloff).
        3. **Distorted Wave:** Typical non-linear load waveform (fundamental + 3rd + 5th + 7th harmonics).
        """)

        f0_c = st.session_state.fundamental_freq
        amp_c = st.session_state.amplitude
        t_c, _, Fs_c = generate_time_vector(
            fundamental_freq=f0_c,
            num_cycles=5,
            sampling_rate=st.session_state.sampling_rate,
        )

        # Generate the 3 waves
        sig_sine = generate_sine_wave(t_c, frequency=f0_c, amplitude=amp_c)
        sig_sq = generate_square_wave(t_c, frequency=f0_c, amplitude=amp_c, method="fourier", num_harmonics=25)
        sig_dist = generate_distorted_wave(t_c, frequency=f0_c, amplitude=amp_c, harmonic_config=st.session_state.harmonic_config)

        # Analyze each
        def quick_eval(s, name):
            m = compute_signal_metrics(s, t_c)
            spec = compute_fourier_spectrum(s, Fs_c)
            h_list, _ = identify_harmonics(spec, configured_f0=f0_c)
            thd = calculate_thd_from_harmonics(h_list)
            return {"name": name, "signal": s, "metrics": m, "spectrum": spec, "thd": thd}

        res_sine = quick_eval(sig_sine, "Sine Wave")
        res_sq = quick_eval(sig_sq, "Square Wave")
        res_dist = quick_eval(sig_dist, "Distorted Wave")

        # Comparison Cards
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title" style="color: #00F5D4;">Pure Sine Wave</div>
                <div class="metric-value" style="color: #00F5D4;">{res_sine['thd']['thd_percent']:.2f} % THD</div>
                <div class="metric-sub">RMS = {res_sine['metrics']['v_rms']:.3f} V | Crest Factor = {res_sine['metrics']['crest_factor']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title" style="color: #F59E0B;">Square Wave (Fourier)</div>
                <div class="metric-value" style="color: #F59E0B;">{res_sq['thd']['thd_percent']:.2f} % THD</div>
                <div class="metric-sub">RMS = {res_sq['metrics']['v_rms']:.3f} V | Theoretical = 48.34%</div>
            </div>
            """, unsafe_allow_html=True)
        with sc3:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-title" style="color: #EC4899;">Distorted Wave</div>
                <div class="metric-value" style="color: #EC4899;">{res_dist['thd']['thd_percent']:.2f} % THD</div>
                <div class="metric-sub">RMS = {res_dist['metrics']['v_rms']:.3f} V | Non-linear Load</div>
            </div>
            """, unsafe_allow_html=True)

        # Multi-signal Waveforms Overlay
        t_c_ms = t_c * 1000.0
        p_c_ms = (1.0 / f0_c) * 1000.0
        m_c = t_c_ms <= (p_c_ms * 3.0)

        fig_all = go.Figure()
        fig_all.add_trace(go.Scatter(x=t_c_ms[m_c], y=sig_sine[m_c], mode="lines", line=dict(color="#00F5D4", width=2.2), name="Pure Sine"))
        fig_all.add_trace(go.Scatter(x=t_c_ms[m_c], y=sig_sq[m_c], mode="lines", line=dict(color="#F59E0B", width=2.0), name="Square Wave"))
        fig_all.add_trace(go.Scatter(x=t_c_ms[m_c], y=sig_dist[m_c], mode="lines", line=dict(color="#EC4899", width=2.0), name="Distorted Wave"))

        apply_dark_plot_theme(
            fig_all,
            title=f"Comparison of Time-Domain Waveforms (f₀ = {f0_c:.1f} Hz, A₁ = {amp_c:.1f} V)",
            x_title="Time (ms)",
            y_title="Voltage [V]",
        )
        st.plotly_chart(fig_all, use_container_width=True)

        st.markdown("""
        **Key Engineering Takeaways for Viva/Demonstration:**
        - **Why Sine has ~0% THD:** A pure sinusoidal signal is composed of a single Dirac delta impulse in the continuous frequency domain. In discrete FFT with coherent sampling, all energy resides strictly in the fundamental bin $k=1$.
        - **Why Square Wave has ~48.3% THD:** A symmetrical square wave has only odd harmonics with amplitude decreasing as $1/n$. The theoretical total harmonic distortion is:
        """)
        st.latex(r"\text{THD}_{\text{square}} = \frac{\sqrt{\sum_{n=3,5,7\dots} (1/n)^2}}{1} = \sqrt{\frac{\pi^2}{8} - 1} \approx 48.34\%")


# =============================================================
# PAGE 5: ABOUT PROJECT & EDUCATIONAL / REPORTS
# =============================================================
elif st.session_state.active_page == "About Project":
    st.markdown("""
    <div class="section-banner">
        <h1 class="section-title">📚 Module 4: Interactive Learning & Report Exports</h1>
        <p class="section-subtitle">Theory Workbench, Viva Questions, and CSV & PDF Laboratory Report Generation</p>
    </div>
    """, unsafe_allow_html=True)

    tab_edu, tab_reports, tab_team = st.tabs(["📖 Interactive Learning Panel", "📄 Download Reports (CSV & PDF)", "👥 Project & Team Credits"])

    with tab_edu:
        st.markdown("### 🎓 Core Mathematical & Engineering Concepts")

        with st.expander("1. What is an Electrical Signal & Fundamental Frequency?", expanded=True):
            st.markdown("""
            An **electrical signal** is a time-varying voltage $v(t)$ or current $i(t)$ that carries energy or information.
            In alternating current (AC) power systems, signals repeat periodically:
            $$v(t) = v(t + T)$$
            The **fundamental period** $T$ is the shortest duration over which the signal repeats itself.
            The **fundamental frequency** $f_0 = 1 / T$ (measured in Hertz, Hz) represents the basic repetition rate (e.g., 50 Hz in Europe/Asia, 60 Hz in the Americas).
            """)

        with st.expander("2. Fourier Series Theory & Orthogonality", expanded=False):
            st.markdown("""
            The French mathematician **Joseph Fourier** proved that any periodic signal $v(t)$ satisfying the Dirichlet conditions
            can be decomposed into an infinite series of sinusoids:
            """)
            st.latex(r"v(t) = a_0 + \sum_{n=1}^{\infty} \left[ a_n \cos(2\pi n f_0 t) + b_n \sin(2\pi n f_0 t) \right]")
            st.markdown("""
            Or in compact amplitude-phase format:
            """)
            st.latex(r"v(t) = a_0 + \sum_{n=1}^{\infty} A_n \sin(2\pi n f_0 t + \phi_n)")
            st.markdown("""
            Where:
            - $n = 1$: **Fundamental frequency component** (carrier frequency).
            - $n = 2, 3, 4 \dots$: **Harmonics** (integer multiples of fundamental frequency).
            - $a_0$: DC bias component (average value).
            """)

        with st.expander("3. Fast Fourier Transform (FFT) Mechanics", expanded=False):
            st.markdown("""
            While the continuous Fourier transform requires analytical integration, digitized signals use the **Discrete Fourier Transform (DFT)**:
            """)
            st.latex(r"X[k] = \sum_{m=0}^{N-1} x[m] e^{-j 2\pi k m / N}")
            st.markdown("""
            The **Fast Fourier Transform (FFT)** algorithm (Cooley-Tukey) computes this in $\mathcal{O}(N \log N)$ operations instead of $\mathcal{O}(N^2)$.
            In this application, exact single-sided amplitude scaling is applied:
            $$A[0] = \frac{|X[0]|}{N}, \quad A[k] = \frac{2|X[k]|}{N} \text{ for } k = 1 \dots \frac{N}{2}-1$$
            """)

        with st.expander("4. Root Mean Square (RMS) & Power Relations", expanded=False):
            st.markdown("""
            The **RMS Voltage** represents the equivalent DC heating voltage dissipated across a resistive load:
            """)
            st.latex(r"V_{\text{RMS}} = \sqrt{\frac{1}{T} \int_0^T v(t)^2 dt} \approx \sqrt{\frac{1}{N} \sum_{i=1}^N v_i^2}")
            st.markdown("""
            By **Parseval's Theorem**, the total RMS is the root-sum-square of the individual harmonic RMS values:
            """)
            st.latex(r"V_{\text{RMS}} = \sqrt{V_{\text{DC}}^2 + V_{1,\text{RMS}}^2 + V_{2,\text{RMS}}^2 + V_{3,\text{RMS}}^2 + \dots}")

        with st.expander("5. Total Harmonic Distortion (THD) & IEEE Standard 519", expanded=False):
            st.markdown("""
            **Total Harmonic Distortion (THD)** measures the ratio of the combined energy of all higher harmonic components
            to the fundamental component:
            """)
            st.latex(r"\text{THD}_F = \frac{\sqrt{\sum_{n=2}^{N} V_{n,\text{RMS}}^2}}{V_{1,\text{RMS}}} \times 100\%")
            st.markdown("""
            **IEEE Standard 519-2022 Voltage Distortion Limits at Point of Common Coupling (PCC):**
            - Bus Voltage $\le 1.0\text{ kV}$: Individual Harmonic $\le 3.0\%$, Total $\text{THD} \le 5.0\%$.
            - Bus Voltage $1.0\text{ kV} < V \le 69\text{ kV}$: Individual Harmonic $\le 1.5\%$, Total $\text{THD} \le 8.0\%$.
            """)

    with tab_reports:
        st.markdown("### 📄 Export Laboratory Analysis Reports")
        st.markdown("""
        Generate and download comprehensive analysis records for your college project documentation,
        laboratory file submission, or presentation viva.
        """)

        # Execute filter comparison for current state so report has complete data
        filt_sig, _, _ = remove_harmonics_fft(
            sig,
            sampling_rate=st.session_state.sampling_rate,
            fundamental_freq=st.session_state.fundamental_freq,
            harmonics_to_remove=st.session_state.selected_filter_harmonics,
        )
        report_comparison = compare_signals(
            original_signal=sig,
            filtered_signal=filt_sig,
            t=t,
            sampling_rate=st.session_state.sampling_rate,
            fundamental_freq=st.session_state.fundamental_freq,
            harmonics_removed=st.session_state.selected_filter_harmonics,
        )

        cfg_summary = {
            "signal_type": st.session_state.signal_type,
            "fundamental_freq": st.session_state.fundamental_freq,
            "amplitude": st.session_state.amplitude,
            "sampling_rate": st.session_state.sampling_rate,
            "duration": st.session_state.duration,
            "noise_percent": st.session_state.noise_percent,
        }

        # CSV Export
        st.markdown("#### 1. Download Structured CSV Report")
        st.caption("Contains signal metadata, electrical measurements, THD before/after filtering, and the complete harmonic spectrum table.")
        csv_content = generate_csv_report(
            signal_config=cfg_summary,
            signal_metrics=metrics,
            harmonics_df=harmonics_df,
            thd_results=report_comparison,
            harmonics_removed=st.session_state.selected_filter_harmonics,
        )
        st.download_button(
            label="📥 Download CSV Report",
            data=csv_content.encode("utf-8"),
            file_name=f"harmonic_analysis_report_{st.session_state.signal_type.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

        st.markdown("---")

        # PDF Export
        st.markdown("#### 2. Download Academic PDF Report")
        st.caption("Professional PDF document compiled with ReportLab containing embedded 3-panel Matplotlib charts, harmonic tables, and IEEE 519 compliance assessment.")
        if REPORTLAB_AVAILABLE:
            if st.button("🔨 Compile Academic PDF Report", key="btn_compile_pdf"):
                with st.spinner("Rendering charts and compiling ReportLab document..."):
                    try:
                        pdf_data = generate_pdf_report(
                            signal_config=cfg_summary,
                            signal_metrics=metrics,
                            harmonics_df=harmonics_df,
                            harmonics_list=harmonics_list,
                            thd_results=report_comparison,
                            harmonics_removed=st.session_state.selected_filter_harmonics,
                            t=t,
                            orig_signal=sig,
                            filt_signal=filt_sig,
                            spectrum=spectrum,
                        )
                        st.session_state.generated_pdf = pdf_data
                        st.success("✅ PDF Report successfully generated!")
                    except Exception as e:
                        st.error(f"Error compiling PDF: {e}")

            if "generated_pdf" in st.session_state:
                st.download_button(
                    label="📥 Download Generated PDF Report",
                    data=st.session_state.generated_pdf,
                    file_name=f"Harmonic_Analysis_Engineering_Report.pdf",
                    mime="application/pdf",
                )
        else:
            st.warning("ReportLab library not found in environment. Please install reportlab to generate PDF reports.")

    with tab_team:
        st.markdown("### 👥 Academic Project Details")
        st.markdown("""
        <div class="metric-container">
            <h3 style="color: #00F5D4; margin: 0 0 6px 0;">Harmonic Analysis of Electrical Signals Using Fourier Series</h3>
            <p style="color: #94A3B8; margin-bottom: 12px;">SIMATS Engineering — Saveetha Institute of Medical And Technical Sciences</p>
            <table style="width: 100%; border-collapse: collapse; color: #E2E8F0; font-size: 0.9rem;">
                <tr style="border-bottom: 1px solid #1E293B;">
                    <td style="padding: 8px 0; color: #94A3B8;">Team Members:</td>
                    <td style="padding: 8px 0; font-weight: 600;">Sivakumar M (192521057) &amp; Srinivas N (192372358)</td>
                </tr>
                <tr style="border-bottom: 1px solid #1E293B;">
                    <td style="padding: 8px 0; color: #94A3B8;">Guided By:</td>
                    <td style="padding: 8px 0; font-weight: 600;">Dr. A. Dhanalakshmi</td>
                </tr>
                <tr style="border-bottom: 1px solid #1E293B;">
                    <td style="padding: 8px 0; color: #94A3B8;">Mathematical Foundation:</td>
                    <td style="padding: 8px 0; font-weight: 600;">Orthogonal Fourier Series, Fast Fourier Transform (FFT), IFFT Filtering</td>
                </tr>
                <tr style="border-bottom: 1px solid #1E293B;">
                    <td style="padding: 8px 0; color: #94A3B8;">Standards Reference:</td>
                    <td style="padding: 8px 0; font-weight: 600;">IEEE Standard 519-2022 & IEC 61000-2-2 Grid Compatibility</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0; color: #94A3B8;">Tech Stack:</td>
                    <td style="padding: 8px 0; font-weight: 600;">Python 3, Streamlit, NumPy, Plotly, Pandas, Matplotlib, ReportLab</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
