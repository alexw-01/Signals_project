"""Report figures for gaps #1, #2 and #4 (and uses matched lengths, gap #5).

Run:  python report_figures.py
Saves PNGs to ./figures/ and also opens them.

  fig1_cutoff_sweep.png        -> #1 windowed sinc at several cutoff frequencies
  fig2_attenuation_vs_len.png  -> #2 passband gain and stopband attenuation vs filter length
  fig3_boundary_effects.png    -> #4 edge transients from finite-length convolution
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from filters import dtft, filter_signal, gain_at, moving_average_ir, windowed_sinc_ir

# Same test signal as the animation
fs = 8000.0
t = np.arange(0.0, 0.25, 1.0 / fs)
f_sig, f_noise = 440.0, 2500.0
rng = np.random.default_rng(0)
s = np.sin(2 * np.pi * f_sig * t)
x = s + 0.8 * np.sin(2 * np.pi * f_noise * t) + 0.15 * rng.standard_normal(len(t))

w = np.linspace(0.0, np.pi, 2048)
f_hz = w * fs / (2 * np.pi)
os.makedirs("figures", exist_ok=True)


def db(v):
    return 20 * np.log10(np.maximum(v, 1e-6))


# ------------------------------------------------------------------ #1 cutoff sweep
M = 25
cutoffs = [600, 1000, 1500, 2000]
fig1, (a_lin, a_db) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
for fc in cutoffs:
    H = np.abs(dtft(windowed_sinc_ir(M, 2 * np.pi * fc / fs), w))
    a_lin.plot(f_hz, H, label=f"$f_c$ = {fc} Hz")
    a_db.plot(f_hz, db(H), label=f"$f_c$ = {fc} Hz")
for ax in (a_lin, a_db):
    ax.axvline(f_sig, color="green", ls=":", lw=1.2)
    ax.axvline(f_noise, color="red", ls=":", lw=1.2)
    ax.grid(True, alpha=0.3)
a_lin.text(f_sig + 30, 1.05, "440 Hz signal", color="green", fontsize=8)
a_lin.text(f_noise + 30, 1.05, "2500 Hz noise", color="red", fontsize=8)
a_lin.set_ylabel(r"$|H(e^{j\omega})|$")
a_lin.set_ylim(-0.05, 1.15)
a_lin.set_title(f"Windowed-sinc response vs cutoff frequency (2M+1 = {2 * M + 1})")
a_lin.legend(loc="upper right")
a_db.set_ylabel("Magnitude (dB)")
a_db.set_ylim(-100, 5)
a_db.set_xlabel("Frequency (Hz)")
a_db.set_xlim(0, fs / 2)
fig1.savefig("figures/fig1_cutoff_sweep.png", dpi=150)

# ------------------------------------------------------------------ #2 attenuation vs length (matched lengths)
fc = 1000.0
wc = 2 * np.pi * fc / fs
lengths = np.arange(5, 102, 2)  # odd lengths so the sinc can match exactly: M = (L-1)/2

ma_pass, ma_stop, sinc_pass, sinc_stop = [], [], [], []
for L in lengths:
    h_ma = moving_average_ir(L)
    h_sc = windowed_sinc_ir((L - 1) // 2, wc)  # 2M+1 = L  -> same length as the MA
    ma_pass.append(gain_at(h_ma, f_sig, fs))
    ma_stop.append(gain_at(h_ma, f_noise, fs))
    sinc_pass.append(gain_at(h_sc, f_sig, fs))
    sinc_stop.append(gain_at(h_sc, f_noise, fs))

fig2, (b_pass, b_stop) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
b_pass.plot(lengths, ma_pass, "o-", ms=3, label="Moving average")
b_pass.plot(lengths, sinc_pass, "s-", ms=3, label="Windowed sinc")
b_pass.axhline(1.0, color="k", lw=0.8, ls="--")
b_pass.set_ylabel("Gain at 440 Hz")
b_pass.set_title("Passband gain (want 1) and stopband attenuation (want low) vs filter length")
b_pass.set_ylim(-0.05, 1.15)
b_pass.legend()
b_pass.grid(True, alpha=0.3)

b_stop.plot(lengths, db(np.array(ma_stop)), "o-", ms=3, label="Moving average")
b_stop.plot(lengths, db(np.array(sinc_stop)), "s-", ms=3, label="Windowed sinc")
b_stop.set_ylabel("Gain at 2500 Hz (dB)")
b_stop.set_xlabel("Filter length (taps)  —  MA: N,  sinc: 2M+1")
b_stop.legend()
b_stop.grid(True, alpha=0.3)
fig2.savefig("figures/fig2_attenuation_vs_len.png", dpi=150)

# Also print a small table for the report
print("Length | MA gain@440  MA dB@2500 | Sinc gain@440  Sinc dB@2500")
for L in [5, 11, 21, 31, 51, 75, 101]:
    i = int(np.where(lengths == L)[0][0])
    print(f"{L:>6} | {ma_pass[i]:>10.3f}  {db(ma_stop[i]):>10.1f} | {sinc_pass[i]:>12.3f}  {db(sinc_stop[i]):>11.1f}")

# ------------------------------------------------------------------ #4 boundary effects
h_sc = windowed_sinc_ir(25, wc)
# Filter the clean tone only, so the only error left is the boundary effect
y_same = filter_signal(s, h_sc)

edge = 120  # samples to show at each end
t_ms = t * 1000
fig3, (c_start, c_end) = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
for ax, sl, title in [(c_start, slice(0, edge), "Start of signal"),
                      (c_end, slice(len(t) - edge, len(t)), "End of signal")]:
    ax.plot(t_ms[sl], s[sl], color="green", lw=1.2, label="Clean s[n]")
    ax.plot(t_ms[sl], y_same[sl], color="tab:orange", lw=1.6, label="Sinc output of s[n]")
    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
    ax.grid(True, alpha=0.3)
# shade the M = 25 samples at each edge where the filter overlaps zero padding
c_start.axvspan(0, 25 / fs * 1000, color="red", alpha=0.12, label="Edge region (M samples)")
c_end.axvspan(t_ms[-25], t_ms[-1], color="red", alpha=0.12)
c_start.set_ylabel("Amplitude")
c_start.legend(loc="lower right", fontsize=8)
fig3.suptitle("Boundary effects: the filter 'sees' zeros past the ends of x[n], so the first and last M outputs are distorted")
fig3.savefig("figures/fig3_boundary_effects.png", dpi=150)

edge_err = np.max(np.abs(y_same[:25] - s[:25]))
mid_err = np.max(np.abs(y_same[100:-100] - s[100:-100]))
print(f"\nMax |y - s| in first 25 samples: {edge_err:.3f}   in the middle: {mid_err:.3f}")
print("Saved figures to ./figures/")

if __name__ == "__main__" and os.environ.get("NO_SHOW") != "1":
    plt.show()