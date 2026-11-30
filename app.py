import streamlit as st
import numpy as np
import cv2
import io
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Page Config & Clean Full-Width Dark UI
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DSP Interactive Studio",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Force Dark Background Everywhere */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #0b1120 !important;
        color: #f8fafc !important;
    }

    /* Completely Hide Header, Sidebar & Toolbar */
    header[data-testid="stHeader"],
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    [data-testid="stToolbar"],
    #MainMenu, footer {
        display: none !important;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px;
    }

    /* Force All Widget Labels & Text to Bright White */
    label, .stMarkdown p, .stRadio label, .stSlider label {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
    }

    /* Radio Navigation Bar Styled as High-Contrast Pills */
    div[role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 12px !important;
        background: #111827 !important;
        padding: 12px 16px !important;
        border-radius: 14px !important;
        border: 1px solid #334155 !important;
        margin-bottom: 1.4rem !important;
    }
    div[role="radiogroup"] > label {
        background: #1e293b !important;
        padding: 10px 18px !important;
        border-radius: 10px !important;
        border: 1px solid #475569 !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
    }
    div[role="radiogroup"] > label:hover {
        border-color: #38bdf8 !important;
        background: #0f172a !important;
    }
    div[role="radiogroup"] > label *,
    div[role="radiogroup"] [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
        font-size: 0.92rem !important;
        font-weight: 700 !important;
    }

    /* File Uploader Dark Theme + Uploaded File Name Bright White */
    [data-testid="stFileUploader"] section {
        background-color: #111827 !important;
        border: 1px dashed #38bdf8 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #f1f5f9 !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #0284c7 !important;
        color: #ffffff !important;
        border: none !important;
    }
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFile"] * {
        color: #f8fafc !important;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(120deg, #0f172a 0%, #1e1b4b 55%, #0c4a6e 100%);
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
    }
    .hero-sub {
        color: #cbd5e1 !important;
        font-size: 0.92rem;
        margin-top: 0.3rem;
    }
    .badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc !important;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 6px;
    }

    /* Custom High-Contrast KPI Cards */
    .kpi-card {
        background: #111827;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.35);
    }
    .kpi-title {
        color: #e2e8f0;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: #38bdf8;
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .kpi-delta-good {
        display: inline-block;
        margin-top: 6px;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* Control Panel Box */
    .control-header {
        color: #38bdf8;
        font-size: 0.95rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }

    /* Section Headings */
    .section-title {
        color: #f8fafc !important;
        font-size: 1.08rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
        border-left: 4px solid #38bdf8;
        padding-left: 10px;
    }

    /* Image Frame & Captions */
    div[data-testid="stImage"] {
        background: #111827 !important;
        border: 1px solid #1e293b !important;
        border-radius: 12px !important;
        padding: 8px !important;
    }
    div[data-testid="stImage"] p, div[data-testid="stCaptionContainer"] p {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
    }
    [data-testid="stAlert"] p {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

plt.style.use("dark_background")
plt.rcParams.update({
    "axes.facecolor": "#0f172a",
    "figure.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "grid.color": "#1e293b",
    "grid.linestyle": "--",
    "axes.grid": True,
    "text.color": "#f8fafc",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1"
})

# -----------------------------------------------------------------------------
# 2. Top Hero Banner & Horizontal Module Switcher
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-card">
    <h1 class="hero-title">🎛️ Digital Signal Processing (DSP) Interactive Studio</h1>
    <p class="hero-sub">Real-Time Frequency & Spatial Domain Simulation with Live Parameter Tuning</p>
    <div>
        <span class="badge">01. Sama (DTFT)</span>
        <span class="badge">02. Waad (Convolution)</span>
        <span class="badge">03. Mariam (Audio Spectrum)</span>
        <span class="badge">04. Alaa (Notch Filter)</span>
        <span class="badge">05. Mai (2D LPF/HPF)</span>
        <span class="badge">06. Aliaa (2D Image Denoising)</span>
    </div>
</div>
""", unsafe_allow_html=True)

module = st.radio(
    "Select Module",
    [
        "🖼️ 2D Image FFT & Denoising (Mai & Aliaa)",
        "🎙️ Audio Interference & Notch Filter (Mariam & Alaa)",
        "📈 1D Signals, DTFT & Convolution (Sama & Waad)"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

# =============================================================================
# MODULE 1: 2D IMAGE PROCESSING & DENOISING (MAI & ALIAA)
# =============================================================================
if "2D Image" in module:
    st.markdown('<div class="control-header">⚙️ Interactive Parameters Control</div>', unsafe_allow_html=True)
    p_col1, p_col2, p_col3, p_col4, p_col5, p_col6 = st.columns([1.4, 1, 1, 1, 1, 1])

    with p_col1:
        uploaded_file = st.file_uploader("Upload Custom Image", type=["jpg", "jpeg", "png"])
    with p_col2:
        u0 = st.slider("Horizontal Freq (u₀)", 10, 90, 40, step=5)
    with p_col3:
        v0 = st.slider("Vertical Freq (v₀)", 10, 90, 30, step=5)
    with p_col4:
        amp = st.slider("Noise Amplitude (A)", 0, 100, 40, step=5)
    with p_col5:
        notch_r = st.slider("2D Notch Radius", 1, 20, 5, step=1)
    with p_col6:
        cutoff_r = st.slider("LPF / HPF Radius (R)", 5, 100, 30, step=5)

    # Load Image
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (256, 256))
    else:
        img_path = Path("data/original_image.jpg")
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE) if img_path.exists() else np.zeros((256, 256), dtype=np.uint8)

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    # Periodic Noise + 2D Notch Filter (Aliaa)
    x, y = np.arange(cols), np.arange(rows)
    X, Y = np.meshgrid(x, y)
    periodic_noise = amp * np.sin(2 * np.pi * (u0 * X / cols + v0 * Y / rows))
    noisy_img = np.clip(img.astype(np.float64) + periodic_noise, 0, 255).astype(np.uint8)

    f_noisy = np.fft.fftshift(np.fft.fft2(noisy_img))
    spec_noisy = cv2.normalize(20 * np.log(np.abs(f_noisy) + 1), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    notch_mask = np.ones((rows, cols), dtype=np.float64)
    cv2.circle(notch_mask, (ccol + u0, crow + v0), notch_r, 0, -1)
    cv2.circle(notch_mask, (ccol - u0, crow - v0), notch_r, 0, -1)

    f_restored = f_noisy * notch_mask
    spec_restored = cv2.normalize(20 * np.log(np.abs(f_restored) + 1), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    restored_img = np.clip(np.abs(np.fft.ifft2(np.fft.ifftshift(f_restored))), 0, 255).astype(np.uint8)

    # Ideal LPF & HPF (Mai)
    f_orig = np.fft.fftshift(np.fft.fft2(img))
    mask_lpf = np.zeros((rows, cols), np.uint8)
    cv2.circle(mask_lpf, (ccol, crow), cutoff_r, 1, -1)
    img_lpf = np.clip(np.abs(np.fft.ifft2(np.fft.ifftshift(f_orig * mask_lpf))), 0, 255).astype(np.uint8)

    mask_hpf = np.ones((rows, cols), np.uint8)
    cv2.circle(mask_hpf, (ccol, crow), cutoff_r, 0, -1)
    img_hpf = np.clip(np.abs(np.fft.ifft2(np.fft.ifftshift(f_orig * mask_hpf))), 0, 255).astype(np.uint8)

    # Metrics
    mse_noisy = float(np.mean((img.astype(np.float64) - noisy_img.astype(np.float64)) ** 2))
    psnr_noisy = 10 * np.log10((255.0 ** 2) / (mse_noisy + 1e-12))
    mse_restored = float(np.mean((img.astype(np.float64) - restored_img.astype(np.float64)) ** 2))
    psnr_restored = 10 * np.log10((255.0 ** 2) / (mse_restored + 1e-12))

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-title">Noisy Image MSE</div><div class="kpi-value">{mse_noisy:.2f}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-title">Restored Image MSE</div><div class="kpi-value">{mse_restored:.2f}</div><span class="kpi-delta-good">↓ {mse_restored - mse_noisy:.2f}</span></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-title">Noisy Image PSNR</div><div class="kpi-value">{psnr_noisy:.2f} dB</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-title">Restored Image PSNR</div><div class="kpi-value">{psnr_restored:.2f} dB</div><span class="kpi-delta-good">↑ +{psnr_restored - psnr_noisy:.2f} dB</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">1. Spatial Domain Restoration (Original → Corrupted → Denoised)</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.image(img, caption="Original Reference Image", use_container_width=True)
    c2.image(noisy_img, caption=f"Corrupted (+Periodic Noise | PSNR: {psnr_noisy:.2f} dB)", use_container_width=True)
    c3.image(restored_img, caption=f"Restored (2D Notch Filter | PSNR: {psnr_restored:.2f} dB)", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">2. 2D Fourier Spectra & Ideal Frequency Filters</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    s1.image(spec_noisy, caption="Noisy 2D Magnitude Spectrum", use_container_width=True)
    s2.image(spec_restored, caption="Notch Filtered Spectrum", use_container_width=True)
    s3.image(img_lpf, caption=f"Ideal Low-Pass Filter (R={cutoff_r})", use_container_width=True)
    s4.image(img_hpf, caption=f"Ideal High-Pass Filter (R={cutoff_r})", use_container_width=True)


# =============================================================================
# MODULE 2: AUDIO INTERFERENCE & NOTCH FILTERING (MARIAM & ALAA)
# =============================================================================
elif "Audio Interference" in module:
    st.markdown('<div class="control-header">🎚️ Audio Interference & Notch Filter Parameters</div>', unsafe_allow_html=True)
    ac0, ac1, ac2, ac3, ac4 = st.columns([1.4, 1, 1, 1, 1.1])
    with ac0:
        uploaded_wav = st.file_uploader("Upload Custom WAV Audio", type=["wav"])
    with ac1:
        f_int = st.slider("Interference Freq (Hz)", 50, 400, 50, step=10)
    with ac2:
        snr_target = st.slider("Target Input SNR (dB)", -5, 20, 5, step=1)
    with ac3:
        q_factor = st.slider("Quality Factor (Q)", 10, 100, 60, step=5)
    with ac4:
        filter_method = st.selectbox("Filtering Method (Alaa)", ["lfilter (Causal 2nd-Order)", "filtfilt (Zero-Phase)"])

    # Load uploaded WAV or fallback to project WAV
    if uploaded_wav is not None:
        fs, raw = wavfile.read(io.BytesIO(uploaded_wav.read()))
    else:
        clean_path = Path("data/audio_clean.wav")
        if clean_path.exists():
            fs, raw = wavfile.read(clean_path)
        else:
            cands = [p for p in sorted(Path("data").glob("*.wav"))
                     if not p.name.startswith(("audio_clean", "audio_noisy", "audio_filtered"))]
            if cands:
                fs, raw = wavfile.read(cands[0])
            else:
                fs = 16000
                t_syn = np.arange(fs * 3) / fs
                raw = np.int16(12000 * np.sin(2 * np.pi * 220 * t_syn) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t_syn)))

    if raw.dtype == np.uint8:
        clean_audio = (raw.astype(np.float64) - 128) / 128.0
    elif np.issubdtype(raw.dtype, np.integer):
        clean_audio = raw.astype(np.float64) / (np.iinfo(raw.dtype).max + 1)
    else:
        clean_audio = raw.astype(np.float64)

    if clean_audio.ndim == 2:
        clean_audio = clean_audio.mean(axis=1)

    N_aud = len(clean_audio)
    t_aud = np.arange(N_aud) / fs
    rms_clean = np.sqrt(np.mean(clean_audio ** 2))
    amp_hum = np.sqrt(2) * rms_clean * (10 ** (-snr_target / 20.0))
    noisy_audio = clean_audio + amp_hum * np.sin(2 * np.pi * f_int * t_aud)

    w0 = 2 * np.pi * float(f_int) / fs
    beta = np.tan(w0 / (2 * float(q_factor)))
    g = 1 / (1 + beta)
    b = np.array([g, -2 * g * np.cos(w0), g])
    a = np.array([1, -2 * g * np.cos(w0), 2 * g - 1])

    filtered_audio = signal.lfilter(b, a, noisy_audio) if "lfilter" in filter_method else signal.filtfilt(b, a, noisy_audio)

    snr_before = 10 * np.log10(np.mean(clean_audio ** 2) / (np.mean((noisy_audio - clean_audio) ** 2) + 1e-12))
    snr_after = 10 * np.log10(np.mean(clean_audio ** 2) / (np.mean((filtered_audio - clean_audio) ** 2) + 1e-12))

    am1, am2, am3 = st.columns(3)
    am1.markdown(f'<div class="kpi-card"><div class="kpi-title">SNR Before Filtering</div><div class="kpi-value">{snr_before:.2f} dB</div></div>', unsafe_allow_html=True)
    am2.markdown(f'<div class="kpi-card"><div class="kpi-title">SNR After Notch Filter</div><div class="kpi-value">{snr_after:.2f} dB</div></div>', unsafe_allow_html=True)
    am3.markdown(f'<div class="kpi-card"><div class="kpi-title">Net SNR Improvement</div><div class="kpi-value">+{snr_after - snr_before:.2f} dB</div><span class="kpi-delta-good">Noise Suppressed</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">1. Listen & Compare Audio Stages</div>', unsafe_allow_html=True)

    def to_wav_bytes(sample_rate, sig):
        buf = io.BytesIO()
        sig_int16 = np.int16(np.round(np.clip(sig, -1.0, 1.0) * 32767))
        wavfile.write(buf, sample_rate, sig_int16)
        return buf.getvalue()

    p1, p2, p3 = st.columns(3)
    with p1:
        st.info("🟢 **1. Clean Original Audio**")
        st.audio(to_wav_bytes(fs, clean_audio), format="audio/wav")
    with p2:
        st.error(f"🔴 **2. Noisy Audio (+{f_int} Hz Tone)**")
        st.audio(to_wav_bytes(fs, noisy_audio), format="audio/wav")
    with p3:
        st.success(f"🔵 **3. Restored Audio ({filter_method.split()[0]})**")
        st.audio(to_wav_bytes(fs, filtered_audio), format="audio/wav")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">2. Frequency Spectrum Analysis (0 – 450 Hz)</div>', unsafe_allow_html=True)

    freqs_aud = np.fft.rfftfreq(N_aud, d=1/fs)
    zoom = freqs_aud <= 450
    spec_noisy_aud = (2 * np.abs(np.fft.rfft(noisy_audio)) / N_aud)[zoom]
    spec_filt_aud = (2 * np.abs(np.fft.rfft(filtered_audio)) / N_aud)[zoom]

    fig_aud, ax_aud = plt.subplots(figsize=(11, 3.8))
    ax_aud.plot(freqs_aud[zoom], spec_noisy_aud, color="#f43f5e", lw=1.5, label=f"Noisy Spectrum ({f_int} Hz Interference)")
    ax_aud.plot(freqs_aud[zoom], spec_filt_aud, color="#10b981", lw=1.5, alpha=0.9, label="Filtered Spectrum (Tone Removed)")
    ax_aud.set_xlabel("Frequency (Hz)")
    ax_aud.set_ylabel("Amplitude")
    ax_aud.legend()
    plt.tight_layout()
    st.pyplot(fig_aud)


# =============================================================================
# MODULE 3: 1D SIGNALS, DTFT & CONVOLUTION (SAMA & WAAD)
# =============================================================================
elif "1D Signals" in module:
    st.markdown('<div class="control-header">📊 1D Signal & LTI Filter Parameters</div>', unsafe_allow_html=True)
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    with sc1:
        f1 = st.slider("Sinusoid 1 Freq f₁ (Hz)", 20, 200, 100, step=10)
    with sc2:
        f2 = st.slider("Sinusoid 2 Freq f₂ (Hz)", 150, 450, 250, step=10)
    with sc3:
        noise_std = st.slider("Gaussian Noise Std", 0.0, 1.0, 0.3, step=0.05)
    with sc4:
        ma_len = st.slider("MA Window (M)", 1, 21, 5, step=2)
    with sc5:
        iir_a = st.slider("1st-Order IIR (a)", 0.1, 0.95, 0.8, step=0.05)

    np.random.seed(0)
    fs_1d, N_1d = 1000, 128
    n_1d = np.arange(N_1d)
    t_1d = n_1d / fs_1d

    clean_1d = 1.0 * np.sin(2 * np.pi * f1 * t_1d) + 0.6 * np.sin(2 * np.pi * f2 * t_1d)
    noisy_1d = clean_1d + noise_std * np.random.randn(N_1d)

    h_ma = np.ones(ma_len) / ma_len
    y_ma = np.convolve(noisy_1d, h_ma, mode="same")
    y_iir = signal.lfilter([1 - iir_a], [1, -iir_a], noisy_1d)

    K_pts = 512
    freqs_1d = np.fft.rfftfreq(K_pts, d=1/fs_1d)
    mag_noisy_1d = np.abs(np.fft.rfft(noisy_1d, K_pts))
    mag_ma_1d = np.abs(np.fft.rfft(y_ma, K_pts))

    st.markdown('<div class="section-title">1. Time-Domain Convolution (FIR Moving Average vs. 1st-Order IIR)</div>', unsafe_allow_html=True)
    fig_t, ax_t = plt.subplots(figsize=(11, 3.3))
    ax_t.plot(t_1d[:80] * 1000, noisy_1d[:80], color="#f43f5e", alpha=0.55, label="Noisy Signal x[n]")
    ax_t.plot(t_1d[:80] * 1000, y_ma[:80], color="#10b981", lw=2, label=f"Moving Average FIR (M={ma_len})")
    ax_t.plot(t_1d[:80] * 1000, y_iir[:80], color="#f59e0b", lw=2, label=f"1st-Order IIR (a={iir_a})")
    ax_t.set_xlabel("Time (ms)")
    ax_t.set_ylabel("Amplitude")
    ax_t.legend(loc="upper right")
    plt.tight_layout()
    st.pyplot(fig_t)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">2. Frequency Domain Magnitude Spectrum |X(f)|</div>', unsafe_allow_html=True)
    fig_f, ax_f = plt.subplots(figsize=(11, 3.3))
    ax_f.plot(freqs_1d, mag_noisy_1d, color="#38bdf8", lw=1.6, label="|X(f)| Input Spectrum")
    ax_f.plot(freqs_1d, mag_ma_1d, color="#10b981", lw=1.6, label="|Y(f)| Filtered Spectrum")
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("|X(f)|")
    ax_f.legend(loc="upper right")
    plt.tight_layout()
    st.pyplot(fig_f)