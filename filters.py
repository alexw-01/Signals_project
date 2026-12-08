"""Shared filter definitions for the DTFNS project.

Import these from any script so every part of the project uses the same filters:
    from filters import moving_average_ir, windowed_sinc_ir, dtft, filter_signal
"""

import numpy as np


def moving_average_ir(N: int) -> np.ndarray:
    """N-point moving average: h[n] = 1/N for 0 <= n <= N-1."""
    return np.ones(N, dtype=float) / N


def windowed_sinc_ir(M: int, cutoff_rad: float) -> np.ndarray:
    """Hann-windowed ideal low-pass, length 2M+1, centered at n = M."""
    n = np.arange(2 * M + 1, dtype=float)
    k = n - M
    h_ideal = np.zeros_like(k)
    h_ideal[k == 0] = cutoff_rad / np.pi
    nz = k != 0
    h_ideal[nz] = np.sin(cutoff_rad * k[nz]) / (np.pi * k[nz])
    return h_ideal * np.hanning(2 * M + 1)


def dtft(h: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """H(e^{jw}) = sum_n h[n] e^{-jwn}, evaluated at each w in omega."""
    n = np.arange(len(h))[:, None]
    return np.sum(h[:, None] * np.exp(-1j * n * omega[None, :]), axis=0)


def gain_at(h: np.ndarray, f_hz: float, fs: float) -> float:
    """|H| at a single frequency in Hz."""
    return float(np.abs(dtft(h, np.array([2 * np.pi * f_hz / fs])))[0])


def filter_signal(signal: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolution, trimmed to the input length and centered on the filter delay."""
    return np.convolve(signal, h, mode="same")
