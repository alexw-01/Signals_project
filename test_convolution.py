"""Gap #3: check np.convolve and our DTFT against small hand-worked examples.

Run:  python test_convolution.py
Every line should print PASS. Copy the hand work into the report's appendix.
"""

import numpy as np

from filters import dtft, moving_average_ir, windowed_sinc_ir


def check(name, got, expected):
    ok = np.allclose(got, expected)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {np.round(got, 4)}, expected {np.round(expected, 4)}")
    return ok


results = []

# --- Example 1: x = [1, 2, 3], h = [1, 1]/2  (2-point moving average)
# y[n] = sum_k x[k] h[n-k]
# y[0] = 1(0.5)                 = 0.5
# y[1] = 1(0.5) + 2(0.5)        = 1.5
# y[2] = 2(0.5) + 3(0.5)        = 2.5
# y[3] = 3(0.5)                 = 1.5
results.append(check("x=[1,2,3] * h=[.5,.5]",
                     np.convolve([1, 2, 3], moving_average_ir(2)),
                     [0.5, 1.5, 2.5, 1.5]))

# --- Example 2: x = [1, 0, -1, 2], h = [1, 2, 1]
# y[0] = 1(1)                         = 1
# y[1] = 1(2) + 0(1)                  = 2
# y[2] = 1(1) + 0(2) + (-1)(1)        = 0
# y[3] = 0(1) + (-1)(2) + 2(1)        = 0
# y[4] = (-1)(1) + 2(2)               = 3
# y[5] = 2(1)                         = 2
results.append(check("x=[1,0,-1,2] * h=[1,2,1]",
                     np.convolve([1, 0, -1, 2], [1, 2, 1]),
                     [1, 2, 0, 0, 3, 2]))

# --- Example 3: convolving with a delta returns the input (identity property)
x = np.array([3.0, -1.0, 4.0, 1.0])
results.append(check("x * delta[n] = x", np.convolve(x, [1.0]), x))

# --- Example 4: output length is len(x) + len(h) - 1
results.append(check("length of full convolution",
                     len(np.convolve(np.ones(10), np.ones(4))), 13))

# --- DTFT checks
# DC gain: H(e^{j0}) = sum h[n]. Moving average sums to 1 exactly.
results.append(check("MA DC gain |H(0)| = 1",
                     np.abs(dtft(moving_average_ir(8), np.array([0.0]))), [1.0]))

# MA nulls at w = 2*pi*k/N.  For N = 4: nulls at pi/2 and pi.
results.append(check("MA N=4 nulls at pi/2, pi",
                     np.abs(dtft(moving_average_ir(4), np.array([np.pi / 2, np.pi]))), [0.0, 0.0]))

# Closed form: |H| = |sin(wN/2) / (N sin(w/2))|
w = np.array([0.3, 1.0, 2.0])
N = 6
results.append(check("MA matches closed-form |sin(wN/2)/(N sin(w/2))|",
                     np.abs(dtft(moving_average_ir(N), w)),
                     np.abs(np.sin(w * N / 2) / (N * np.sin(w / 2)))))

# Windowed sinc: gain ~1 well inside passband, ~0 well inside stopband
h = windowed_sinc_ir(25, np.pi / 4)
passband = np.abs(dtft(h, np.array([np.pi / 16])))[0]
print(f"{'PASS' if abs(passband - 1) < 0.01 else 'FAIL'}  sinc passband |H(pi/16)| ~ 1: got {passband:.5f}")
results.append(abs(passband - 1) < 0.01)
stop = np.abs(dtft(h, np.array([np.pi / 2])))[0]
print(f"{'PASS' if stop < 0.01 else 'FAIL'}  sinc stopband |H(pi/2)| < 0.01: got {stop:.5f}")
results.append(stop < 0.01)

print(f"\n{sum(results)}/{len(results)} checks passed")