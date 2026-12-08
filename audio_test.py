"""
Audio test for the DTFNS filtering project.

Builds the same noisy test signal as the animation script (440 Hz tone +
2500 Hz interference + white noise), runs it through the moving-average and
windowed-sinc filters, and writes each version to a .wav file so we can
listen to the difference. On macOS it also plays them back in order.

Usage:
    python audio_test.py                 # synthetic tone, plays on macOS
    python audio_test.py --no-play       # just write the .wav files
    python audio_test.py --input my.wav  # use a real 16-bit mono/stereo recording as s[n]

1_clean_s.wav: the pure 440 Hz tone, which is our target
2_noisy_x.wav: the tone with a loud 2500 Hz whine and some hiss
3_moving_avg_y.wav: the moving-average output
4_windowed_sinc_y.wav: the windowed-sinc output

"""

import argparse
import os
import subprocess
import sys
import wave

import numpy as np

# ---------------------------------------------------------------- parameters
FS_DEFAULT = 8000          # Hz (used for the synthetic signal)
DURATION = 2.0             # s  (long enough to actually hear)
F_SIG = 440.0              # desired tone (Hz)
F_NOISE = 2500.0           # interfering tone (Hz)
FC_HZ = 1000.0             # sinc cutoff (Hz)
N_MA = 12                  # moving-average length
M_SINC = 25                # sinc half-length -> 2M+1 = 51 taps
FADE_S = 0.02              # fade in/out to avoid clicks at the ends
OUT_DIR = "audio_out"


# ---------------------------------------------------------------- filters (same as animation script)
def moving_average_ir(N):
    return np.ones(N) / N


def windowed_sinc_ir(M, cutoff_rad):
    k = np.arange(2 * M + 1) - M
    h = np.where(k == 0, cutoff_rad / np.pi,
                 np.sin(cutoff_rad * k) / (np.pi * np.where(k == 0, 1, k)))
    return h * np.hanning(2 * M + 1)


def filter_signal(x, h):
    return np.convolve(x, h, mode="same")


# ---------------------------------------------------------------- wav helpers (stdlib only, no scipy needed)
def read_wav_mono(path):
    with wave.open(path, "rb") as f:
        if f.getsampwidth() != 2:
            sys.exit("Only 16-bit PCM .wav files are supported.")
        fs = f.getframerate()
        data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(float)
        if f.getnchannels() > 1:
            data = data.reshape(-1, f.getnchannels()).mean(axis=1)
    return data / 32768.0, fs


def write_wav(path, signal, fs, peak):
    """Write float signal to 16-bit wav using a shared peak so loudness is comparable."""
    scaled = np.clip(signal / peak * 0.9, -1.0, 1.0)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(fs))
        f.writeframes((scaled * 32767).astype(np.int16).tobytes())


def apply_fade(sig, fs):
    n = int(FADE_S * fs)
    ramp = np.linspace(0.0, 1.0, n)
    sig = sig.copy()
    sig[:n] *= ramp
    sig[-n:] *= ramp[::-1]
    return sig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="optional 16-bit .wav to use as the clean signal s[n]")
    ap.add_argument("--no-play", action="store_true", help="write files without playing them")
    args = ap.parse_args()

    rng = np.random.default_rng(0)

    if args.input:
        s, fs = read_wav_mono(args.input)
        s = s / max(np.max(np.abs(s)), 1e-12)
        t = np.arange(len(s)) / fs
    else:
        fs = FS_DEFAULT
        t = np.arange(0.0, DURATION, 1.0 / fs)
        s = np.sin(2 * np.pi * F_SIG * t)

    if F_NOISE >= fs / 2:
        sys.exit(f"F_NOISE ({F_NOISE} Hz) must be below Nyquist ({fs / 2} Hz).")

    d = 0.8 * np.sin(2 * np.pi * F_NOISE * t) + 0.15 * rng.standard_normal(len(t))
    x = s + d

    wc = 2 * np.pi * FC_HZ / fs
    y_ma = filter_signal(x, moving_average_ir(N_MA))
    y_sinc = filter_signal(x, windowed_sinc_ir(M_SINC, wc))

    signals = {
        "1_clean_s": s,
        "2_noisy_x": x,
        "3_moving_avg_y": y_ma,
        "4_windowed_sinc_y": y_sinc,
    }
    signals = {k: apply_fade(v, fs) for k, v in signals.items()}

    # One shared peak -> relative loudness is preserved (you'll hear the MA's passband loss)
    peak = max(np.max(np.abs(v)) for v in signals.values())

    os.makedirs(OUT_DIR, exist_ok=True)
    paths = []
    for name, sig in signals.items():
        p = os.path.join(OUT_DIR, f"{name}.wav")
        write_wav(p, sig, fs, peak)
        paths.append(p)

    # Simple numeric check to go with the listening test
    def rms(v):
        return np.sqrt(np.mean(v ** 2))

    print(f"Wrote {len(paths)} files to ./{OUT_DIR}/  (fs = {fs} Hz)")
    print(f"{'signal':<22}{'RMS':>8}{'error vs s (dB SNR)':>24}")
    for name, sig in signals.items():
        err = sig - signals["1_clean_s"]
        snr = np.inf if rms(err) == 0 else 20 * np.log10(rms(signals['1_clean_s']) / rms(err))
        print(f"{name:<22}{rms(sig):>8.3f}{snr:>24.1f}")

    if not args.no_play:
        if sys.platform == "darwin":
            for p in paths:
                print(f"Playing {p} ...")
                subprocess.run(["afplay", p], check=False)
        else:
            print("Auto-play is macOS only; open the .wav files in any audio player.")


if __name__ == "__main__":
    main()