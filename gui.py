"""Interactive filter explorer for live demonstrations.

Run:  python interactive_explorer.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider

from filters import dtft, filter_signal, moving_average_ir, windowed_sinc_ir
from Signals_project.noise_scenarios import FC_HZ, FS, M_SINC, N_MA, SCENARIOS, make_signals, snr_db

scenario_names = list(SCENARIOS.keys())
current_scenario = scenario_names[0]

sl = slice(400, 560)  # 20 ms steady-state window
w = np.linspace(0.0, np.pi, 512)
f_hz = w * FS / (2.0 * np.pi)

fig, (ax_t, ax_f) = plt.subplots(2, 1, figsize=(11, 7.5))
fig.subplots_adjust(left=0.28, bottom=0.28, right=0.97, top=0.94, hspace=0.38)

t, s, _, x = make_signals(current_scenario)
t_ms = (t[sl] - t[sl.start]) * 1000.0
fft_f = np.fft.rfftfreq(len(x), d=1.0 / FS)

# Time-domain lines
line_x, = ax_t.plot(t_ms, x[sl], color="tab:gray", alpha=0.55, lw=1.0, label="Noisy x[n]")
line_s, = ax_t.plot(t_ms, s[sl], "k--", lw=1.1, label="Clean s[n]")
line_ma, = ax_t.plot(t_ms, np.zeros_like(t_ms), color="tab:blue", lw=1.6, label="MA y[n]")
line_sc, = ax_t.plot(t_ms, np.zeros_like(t_ms), color="tab:orange", lw=1.8, label="Sinc y[n]")
ax_t.set_ylim(-2.4, 2.4)
ax_t.set_xlabel("Time (ms)")
ax_t.set_ylabel("Amplitude")
ax_t.set_title("Time-Domain Comparison (Steady-State Window)")
ax_t.grid(True, alpha=0.3)
ax_t.legend(loc="upper right", ncol=4, fontsize=8)

# Frequency-domain lines
line_X, = ax_f.plot(fft_f, np.zeros_like(fft_f), ":", color="tab:gray", alpha=0.75, label="Norm |X(f)|")
line_Yma, = ax_f.plot(fft_f, np.zeros_like(fft_f), "--", color="tab:blue", alpha=0.75, label="Norm |Y_ma|")
line_Ysc, = ax_f.plot(fft_f, np.zeros_like(fft_f), "--", color="tab:orange", alpha=0.75, label="Norm |Y_sinc|")
line_Hma, = ax_f.plot(f_hz, np.zeros_like(f_hz), color="tab:blue", lw=1.8, label="|H_ma(f)|")
line_Hsc, = ax_f.plot(f_hz, np.zeros_like(f_hz), color="tab:orange", lw=1.8, label="|H_sinc(f)|")
ax_f.set_xlim(0, FS / 2)
ax_f.set_ylim(-0.05, 1.15)
ax_f.set_xlabel("Frequency (Hz)")
ax_f.set_ylabel("Gain / Norm. Mag.")
ax_f.set_title("Magnitude Response & Normalized Spectra")
ax_f.grid(True, alpha=0.3)
ax_f.legend(loc="upper right", ncol=3, fontsize=8)

snr_box = ax_t.text(
    0.015, 0.06, "", transform=ax_t.transAxes, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="0.7")
)

# Widgets
ax_radio = fig.add_axes([0.02, 0.52, 0.21, 0.28])
ax_radio.set_title("Noise d[n] Preset", fontsize=9)
radio = RadioButtons(ax_radio, scenario_names, active=0)

sl_fnoise = Slider(fig.add_axes([0.28, 0.17, 0.65, 0.03]), "f_noise (Hz)", 200, 3800, valinit=2500, valstep=25)
sl_fc     = Slider(fig.add_axes([0.28, 0.12, 0.65, 0.03]), "Cutoff fc (Hz)", 300, 3000, valinit=FC_HZ, valstep=25)
sl_N      = Slider(fig.add_axes([0.28, 0.07, 0.65, 0.03]), "MA length N", 2, 60, valinit=N_MA, valstep=1)
sl_M      = Slider(fig.add_axes([0.28, 0.02, 0.65, 0.03]), "Sinc half-len M", 2, 60, valinit=M_SINC, valstep=1)

btn_save = Button(fig.add_axes([0.04, 0.42, 0.17, 0.05]), "Save Snapshot")


def update(_=None):
    N = int(sl_N.val)
    M = int(sl_M.val)
    wc = 2.0 * np.pi * sl_fc.val / FS

    _, s_cur, _, x_cur = make_signals(current_scenario, f_noise_override=sl_fnoise.val)
    h_ma = moving_average_ir(N)
    h_sc = windowed_sinc_ir(M, wc)
    y_ma = filter_signal(x_cur, h_ma)
    y_sc = filter_signal(x_cur, h_sc)

    line_x.set_ydata(x_cur[sl])
    line_ma.set_ydata(y_ma[sl])
    line_sc.set_ydata(y_sc[sl])

    X_mag = np.abs(np.fft.rfft(x_cur))
    norm = max(np.max(X_mag), 1e-12)
    line_X.set_ydata(X_mag / norm)
    line_Yma.set_ydata(np.abs(np.fft.rfft(y_ma)) / norm)
    line_Ysc.set_ydata(np.abs(np.fft.rfft(y_sc)) / norm)
    line_Hma.set_ydata(np.abs(dtft(h_ma, w)))
    line_Hsc.set_ydata(np.abs(dtft(h_sc, w)))

    trim = max(M, N)
    snr_box.set_text(
        f"Input SNR: {snr_db(s_cur, x_cur, trim):.1f} dB  |  "
        f"MA (N={N}): {snr_db(s_cur, y_ma, trim):.1f} dB  |  "
        f"Sinc (2M+1={2*M+1}): {snr_db(s_cur, y_sc, trim):.1f} dB"
    )
    fig.canvas.draw_idle()


def on_radio(label):
    global current_scenario
    current_scenario = label
    _, default_f, _ = SCENARIOS[label]
    sl_fnoise.eventson = False
    sl_fnoise.set_val(default_f)
    sl_fnoise.eventson = True
    update()


def on_save(_):
    os.makedirs("figures", exist_ok=True)
    path = "figures/interactive_snapshot.png"
    fig.savefig(path, dpi=180)
    print(f"Saved {path}")


radio.on_clicked(on_radio)
for sl_w in (sl_fnoise, sl_fc, sl_N, sl_M):
    sl_w.on_changed(update)
btn_save.on_clicked(on_save)

update()
plt.show()