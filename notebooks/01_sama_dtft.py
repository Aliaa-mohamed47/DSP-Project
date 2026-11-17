"""
Student 1 - Mathematical Signal & DTFT
--------------------------------------
1) Generate a signal = two sinusoids + Gaussian noise
2) Compute the DTFT from its defining equation using loops
3) Plot magnitude and phase spectra
"""
import os
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)                       # so results are repeatable

# ---------------------------------------------------------------
# 1) Signal generation
# ---------------------------------------------------------------
fs = 1000                               # sampling frequency (Hz)
N = 64                                  # short signal (as the project requires)
n = np.arange(N)                        # sample index n = 0 ... N-1
t = n / fs                              # time in seconds

f1, f2 = 100, 250                       # the two sinusoid frequencies (Hz)
A1, A2 = 1.0, 0.6                       # amplitudes
noise_std = 0.3                         # Gaussian noise standard deviation

clean = A1 * np.sin(2 * np.pi * f1 * t) + A2 * np.sin(2 * np.pi * f2 * t)
noise = noise_std * np.random.randn(N)
x = clean + noise

# ---------------------------------------------------------------
# 2) DTFT from the definition:  X(w) = sum_{n=0}^{N-1} x[n] e^{-j w n}
#    (manual, with loops - no FFT used here)
# ---------------------------------------------------------------
K = 512                                 # number of frequency points
w = np.linspace(-np.pi, np.pi, K, endpoint=False)   # angular frequency (rad/sample)
X = np.zeros(K, dtype=complex)

for k in range(K):                      # loop over frequency points
    total = 0j
    for i in range(N):                  # loop over samples
        total += x[i] * np.exp(-1j * w[k] * i)
    X[k] = total

magnitude = np.abs(X)
phase = np.angle(X)                     # in radians, range (-pi, pi]
f_axis = w * fs / (2 * np.pi)           # convert rad/sample -> Hz (for reading the plot)

# ---------------------------------------------------------------
# Sanity check against NumPy FFT (only for verification)
# ---------------------------------------------------------------
X_fft = np.fft.fft(x, K)                # same K points, 0 ... 2*pi
X_fft = np.fft.fftshift(X_fft)          # reorder to -pi ... pi
print("Max difference vs np.fft:", np.max(np.abs(X - X_fft)))

# Find the strongest positive-frequency peaks
pos = f_axis > 0
idx = np.argsort(magnitude[pos])[::-1]
peaks = []
for j in idx:
    f_candidate = f_axis[pos][j]
    if all(abs(f_candidate - p) > 30 for p in peaks):
        peaks.append(f_candidate)
    if len(peaks) == 2:
        break
print("Detected peaks (Hz):", sorted(np.round(peaks, 1)))

# ---------------------------------------------------------------
# 3) Plots
# ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 8))

ax[0, 0].plot(n, clean, "g")
ax[0, 0].set_title("Clean signal (two sinusoids)")
ax[0, 0].set_xlabel("n (sample)"); ax[0, 0].set_ylabel("x[n]"); ax[0, 0].grid(True)

ax[0, 1].plot(n, x, "r")
ax[0, 1].set_title("Noisy signal (sinusoids + Gaussian noise)")
ax[0, 1].set_xlabel("n (sample)"); ax[0, 1].set_ylabel("x[n]"); ax[0, 1].grid(True)

ax[1, 0].plot(w, magnitude)
ax[1, 0].set_title("DTFT magnitude |X(w)|")
ax[1, 0].set_xlabel("w (rad/sample)"); ax[1, 0].set_ylabel("|X(w)|"); ax[1, 0].grid(True)
ax[1, 0].set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax[1, 0].set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])

ax[1, 1].plot(w, phase)
ax[1, 1].set_title("DTFT phase angle X(w)")
ax[1, 1].set_xlabel("w (rad/sample)"); ax[1, 1].set_ylabel("phase (rad)"); ax[1, 1].grid(True)
ax[1, 1].set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax[1, 1].set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])

plt.tight_layout()

out_dir = os.path.dirname(os.path.abspath(__file__))        # نفس فولدر السكربت
plt.savefig(os.path.join(out_dir, "student1_results.png"), dpi=150)
print("Saved plot in:", out_dir)
plt.show()                                                  # عشان الرسمة تظهر على الشاشة
