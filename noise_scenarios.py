"""Multi-d[n] noise study and static y[n] vs x[n] report figures.

Run:  python noise_scenarios.py
Saves figures/fig4_noise_scenarios.png and figures/fig5_time_freq_comparison.png.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from filters import dtft, filter_signal, moving_average_ir, windowed_sinc_ir

FS = 8000.0
DURATION = 0.25
F_SIG = 440.0
FC_HZ = 1000.0
N_MA = 12
M_SINC = 25

# Preset noise definitions: (tone_amp, default_f_noise_hz, white_noise_std)
SCENARIOS = {
    "Out-of-band (2500 Hz)": (0.8, 2500.0, 0.15),
    "Near-cutoff (1150 Hz)": (0.8, 1150.0, 0.15),
    "In-band (500 Hz)":      (0.8, 500.0,  0.15),
    "Broadband white":       (0.0, 2500.0, 0.60),
}


def make_signals(scenario_name: str, f_noise_override: float | None = None, seed: int = 0):
    t = np.arange(0.0, DURATION, 1.0 / FS)
    rng = np.random.default_rng(seed)
    s = np.sin(2.0 * np.pi * F_SIG * t)
    tone_amp, f_default, white_std = SCENARIOS[scenario_name]
    f_noise = f_default if f_noise_override is None else f_noise_override
    d = tone_amp * np.sin(2.0 * np.pi * f_noise * t) + white_std * rng.standard_normal(len(t))
    return t, s, d, s + d


def snr_db(clean: np.ndarray, test: np.ndarray, trim: int = M_SINC) -> float:
    """Steady-state SNR (dB), trimming filter edge transients."""
    c = clean[trim:-trim]
    err = test[trim:-trim] - c
    rms_err = np.sqrt(np.mean(err ** 2))
    if rms_err == 0:
        return float("inf")
    return float(20.0 * np.log10(np.sqrt(np.mean(c ** 2)) / rms_err))


def main():
    os.makedirs("figures", exist_ok=True)
    wc = 2.0 * np.pi * FC_HZ / FS
    h_ma = moving_average_ir(N_MA)
    h_sinc = windowed_sinc_ir(M_SINC, wc)

    # --- Figure 4: 2x2 grid of d[n] scenarios (#1)
    fig4, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, constrained_layout=True)
    sl = slice(400, 560)  # 20 ms steady-state window

    print(f"{'Scenario':<24} | {'Input SNR':>10} | {'MA SNR (N=12)':>14} | {'Sinc SNR (L=51)':>15}")
    print("-" * 72)

    for ax, name in zip(axes.flat, SCENARIOS):
        t, s, _, x = make_signals(name)
        y_ma = filter_signal(x, h_ma)
        y_sinc = filter_signal(x, h_sinc)

        in_snr = snr_db(s, x)
        ma_snr = snr_db(s, y_ma)
        sc_snr = snr_db(s, y_sinc)
        print(f"{name:<24} | {in_snr:>8.1f} dB | {ma_snr:>12.1f} dB | {sc_snr:>13.1f} dB")

        t_ms = (t[sl] - t[sl.start]) * 1000.0
        ax.plot(t_ms, x[sl], color="tab:gray", alpha=0.55, lw=1.0, label="Noisy x[n]")
        ax.plot(t_ms, s[sl], "k--", lw=1.1, alpha=0.8, label="Clean s[n]")
        ax.plot(t_ms, y_ma[sl], color="tab:blue", lw=1.5, label=f"MA ({ma_snr:.1f} dB)")
        ax.plot(t_ms, y_sinc[sl], color="tab:orange", lw=1.7, label=f"Sinc ({sc_snr:.1f} dB)")
        ax.set_title(f"{name}  (Input SNR: {in_snr:.1f} dB)")
        ax.set_ylim(-2.3, 2.3)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    for ax in axes[1, :]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Amplitude")
    fig4.suptitle(f"Effect of Noise Selection d[n] on Filter Outputs (fc = {FC_HZ:.0f} Hz)")
    fig4.savefig("figures/fig4_noise_scenarios.png", dpi=200)

    # --- Figure 5: Static zoomed y[n] vs x[n] + spectra for baseline (#2)
    t, s, _, x = make_signals("Out-of-band (2500 Hz)")
    y_ma = filter_signal(x, h_ma)
    y_sinc = filter_signal(x, h_sinc)

    w = np.linspace(0.0, np.pi, 1024)
    f_hz = w * FS / (2.0 * np.pi)
    fft_f = np.fft.rfftfreq(len(x), d=1.0 / FS)
    X_mag = np.abs(np.fft.rfft(x))
    norm = max(np.max(X_mag), 1e-12)

    fig5, (ax_t, ax_f) = plt.subplots(2, 1, figsize=(9.5, 6.5), constrained_layout=True)
    t_ms = (t[sl] - t[sl.start]) * 1000.0
    ax_t.plot(t_ms, x[sl], color="tab:gray", alpha=0.6, label="Noisy x[n]")
    ax_t.plot(t_ms, s[sl], "k--", lw=1.2, label="Clean s[n]")
    ax_t.plot(t_ms, y_ma[sl], color="tab:blue", lw=1.6, label=f"MA y[n] (N={N_MA})")
    ax_t.plot(t_ms, y_sinc[sl], color="tab:orange", lw=1.8, label=f"Sinc y[n] (2M+1={2*M_SINC+1})")
    ax_t.set_xlabel("Time (ms)")
    ax_t.set_ylabel("Amplitude")
    ax_t.set_title("Time-Domain Comparison: x[n] vs Filtered Outputs y[n]")
    ax_t.set_ylim(-2.2, 2.2)
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(loc="upper right", ncol=4, fontsize=8)

    ax_f.plot(fft_f, X_mag / norm, ":", color="tab:gray", alpha=0.75, label="Norm |X(f)|")
    ax_f.plot(fft_f, np.abs(np.fft.rfft(y_ma)) / norm, "--", color="tab:blue", alpha=0.8, label="Norm |Y_ma(f)|")
    ax_f.plot(fft_f, np.abs(np.fft.rfft(y_sinc)) / norm, "--", color="tab:orange", alpha=0.8, label="Norm |Y_sinc(f)|")
    ax_f.plot(f_hz, np.abs(dtft(h_ma, w)), color="tab:blue", lw=1.8, label="|H_ma(f)|")
    ax_f.plot(f_hz, np.abs(dtft(h_sinc, w)), color="tab:orange", lw=1.8, label="|H_sinc(f)|")
    ax_f.set_xlim(0, FS / 2)
    ax_f.set_ylim(-0.05, 1.15)
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("Gain / Norm. Mag.")
    ax_f.set_title("Frequency-Domain Comparison: Filter Responses & Output Spectra")
    ax_f.grid(True, alpha=0.3)
    ax_f.legend(loc="upper right", ncol=3, fontsize=8)

    fig5.savefig("figures/fig5_time_freq_comparison.png", dpi=200)
    print("\nSaved fig4_noise_scenarios.png and fig5_time_freq_comparison.png to ./figures/")
    plt.show()


if __name__ == "__main__":
    main()