import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

fs = 8000.0
duration = 0.25
t = np.arange(0.0, duration, 1.0 / fs)
n_samples = len(t)

f_sig = 440.0       # Desired tone (Hz)
f_noise = 2500.0    # Unwanted out-of-band tone (Hz)
fc_hz = 1000.0      # Windowed-sinc cutoff frequency (Hz)
wc = 2.0 * np.pi * fc_hz / fs

N_ma = 12           # Moving-average length
M_sinc = 25         # Windowed-sinc half-length -> length 2*M_sinc + 1 = 51

rng = np.random.default_rng(0)
s = np.sin(2.0 * np.pi * f_sig * t)
d = 0.8 * np.sin(2.0 * np.pi * f_noise * t) + 0.15 * rng.standard_normal(n_samples)
x = s + d

# Filter Impulse Responses & DTFT
w = np.linspace(0.0, np.pi, 1024)
freqs_hz = w * fs / (2.0 * np.pi)


def moving_average_ir(N: int) -> np.ndarray:
    return np.ones(N, dtype=float) / N


def windowed_sinc_ir(M: int, cutoff_rad: float) -> np.ndarray:
    n = np.arange(2 * M + 1, dtype=float)
    k = n - M
    h_ideal = np.zeros_like(k)
    h_ideal[k == 0] = cutoff_rad / np.pi
    nz = k != 0
    h_ideal[nz] = np.sin(cutoff_rad * k[nz]) / (np.pi * k[nz])
    return h_ideal * np.hanning(2 * M + 1)


def dtft(h: np.ndarray, omega: np.ndarray) -> np.ndarray:
    n = np.arange(len(h))[:, None]
    return np.sum(h[:, None] * np.exp(-1j * n * omega[None, :]), axis=0)


def filter_signal(signal: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.convolve(signal, h, mode="same")


h_ma_init = moving_average_ir(N_ma)
h_sinc_init = windowed_sinc_ir(M_sinc, wc)
H_ma_init = dtft(h_ma_init, w)
H_sinc_init = dtft(h_sinc_init, w)

# Static Frequency Response Figure (Magnitude & Phase in Degrees)
fig_static, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)

ax_mag.plot(freqs_hz, np.abs(H_ma_init), label=f"Moving Avg (N={N_ma})")
ax_mag.plot(freqs_hz, np.abs(H_sinc_init), label=f"Windowed Sinc (2M+1={2 * M_sinc + 1}, fc={fc_hz:.0f} Hz)")
ax_mag.set_ylabel("|H(e^{j\\omega})|")
ax_mag.set_title("DTFT Magnitude and Phase Responses")
ax_mag.set_ylim(-0.05, 1.15)
ax_mag.grid(True, alpha=0.3)
ax_mag.legend(loc="upper right")

ax_phase.plot(freqs_hz, np.rad2deg(np.unwrap(np.angle(H_ma_init))), label="Moving Avg Phase")
ax_phase.plot(freqs_hz, np.rad2deg(np.unwrap(np.angle(H_sinc_init))), label="Windowed Sinc Phase")
ax_phase.set_xlabel("Frequency (Hz)")
ax_phase.set_ylabel("Phase (degrees)")
ax_phase.set_xlim(0.0, fs / 2.0)
ax_phase.grid(True, alpha=0.3)
ax_phase.legend(loc="upper right")

# Synchronized Animation (Time Window + Magnitude & Spectra)
fig_anim, (ax_time, ax_spec) = plt.subplots(2, 1, figsize=(9, 7.5), constrained_layout=True)

win = 200
win_ms = win / fs * 1000.0
line_x, = ax_time.plot([], [], label="Noisy x[n]", color="tab:gray", alpha=0.7)
line_y_ma, = ax_time.plot([], [], label="MA y[n]", color="tab:blue", linewidth=1.6)
line_y_sinc, = ax_time.plot([], [], label="Sinc y[n]", color="tab:orange", linewidth=1.8)
ax_time.set_xlim(0.0, win_ms)
ax_time.set_ylim(-2.2, 2.2)
ax_time.set_xlabel("Window Time (ms)")
ax_time.set_ylabel("Amplitude")
ax_time.set_title("Time-Domain Filtering Comparison")
ax_time.legend(loc="upper right", ncol=3)
ax_time.grid(True, alpha=0.3)

fft_freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
scale = 2.0 / n_samples
X_mag = np.abs(np.fft.rfft(x)) * scale
spec_norm = max(np.max(X_mag), 1e-12)

ax_spec.plot(fft_freqs, X_mag / spec_norm, ":", color="tab:gray", alpha=0.75, label="Norm |X(f)|")
line_spec_ma, = ax_spec.plot([], [], "--", color="tab:blue", alpha=0.75, label="Norm |Y_ma(f)|")
line_spec_sinc, = ax_spec.plot([], [], "--", color="tab:orange", alpha=0.75, label="Norm |Y_sinc(f)|")
line_H_ma, = ax_spec.plot([], [], color="tab:blue", linewidth=1.8, label="|H_ma(f)|")
line_H_sinc, = ax_spec.plot([], [], color="tab:orange", linewidth=1.8, label="|H_sinc(f)|")
ax_spec.set_xlim(0.0, fs / 2.0)
ax_spec.set_ylim(-0.05, 1.15)
ax_spec.set_xlabel("Frequency (Hz)")
ax_spec.set_ylabel("Gain / Norm. Mag.")
ax_spec.set_title("Magnitude Response & Spectra")
ax_spec.legend(loc="upper right", ncol=3, fontsize=8)
ax_spec.grid(True, alpha=0.3)

order_badge = ax_spec.text(
    0.02, 0.92, "", transform=ax_spec.transAxes,
    fontsize=9, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="0.7")
)

# Precompute filtered outputs and spectra across odd filter lengths/orders
orders = np.arange(5, 55, 4)
hold_frames = 6  # Increase this to hold each filter order longer
base_sweep = list(orders) + list(orders[::-1])
sweep_orders = [k for k in base_sweep for _ in range(hold_frames)]
starts = list(range(0, n_samples - win, 10))
total_frames = max(len(starts), len(sweep_orders))

order_cache = {}
for k_val in orders:
    k_int = int(k_val)
    h_a = moving_average_ir(k_int)
    h_s = windowed_sinc_ir(k_int, wc)
    y_a = filter_signal(x, h_a)
    y_s = filter_signal(x, h_s)
    order_cache[k_int] = (
        y_a,
        y_s,
        np.abs(dtft(h_a, w)),
        np.abs(dtft(h_s, w)),
        np.abs(np.fft.rfft(y_a)) * scale / spec_norm,
        np.abs(np.fft.rfft(y_s)) * scale / spec_norm,
    )


def update(frame_idx):
    start = starts[frame_idx % len(starts)]
    k_cur = int(sweep_orders[frame_idx % len(sweep_orders)])
    y_a, y_s, H_a, H_s, Y_a_mag, Y_s_mag = order_cache[k_cur]

    seg_t = (t[start:start + win] - t[start]) * 1000.0
    line_x.set_data(seg_t, x[start:start + win])
    line_y_ma.set_data(seg_t, y_a[start:start + win])
    line_y_sinc.set_data(seg_t, y_s[start:start + win])

    line_H_ma.set_data(freqs_hz, H_a)
    line_H_sinc.set_data(freqs_hz, H_s)
    line_spec_ma.set_data(fft_freqs, Y_a_mag)
    line_spec_sinc.set_data(fft_freqs, Y_s_mag)
    order_badge.set_text(f"K={k_cur} | MA N={k_cur}, Sinc 2M+1={2 * k_cur + 1}")

    return line_x, line_y_ma, line_y_sinc, line_H_ma, line_H_sinc, line_spec_ma, line_spec_sinc, order_badge


ani = FuncAnimation(fig_anim, update, frames=total_frames, interval=60, blit=False)
plt.show()
