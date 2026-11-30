#!/usr/bin/env python
"""Compare the computed bulk-Fe transmission with the channel count of the band structure.

Usage: python compare_fe.py Fe_hr.dat transmission_lr.npy EMIN EMAX NUM [NB NC [SB SC]]
For a perfect crystal the transmission at a transverse k-point equals the number of
right-moving channels along a1, counted from H(R) / ndegen with a dense k1 sampling.
Optional NB NC: transverse grid (uniform, Gamma-centered, along a2 and a3); the reference
is the mean channel count over the grid. Optional SB SC: shift of the grid in units of the
grid spacing (default 0 0). The grid convention of the Quatrex run must be the same.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w90_hr_to_quatrex import read_hr

hr, tfile = sys.argv[1], sys.argv[2]
emin, emax, num = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
nb, nc = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (1, 1)
sb, sc = (float(sys.argv[8]), float(sys.argv[9])) if len(sys.argv) > 9 else (0.0, 0.0)

R, ndeg, H = read_hr(hr)
Hn = H / ndeg[:, None, None]
energies = np.linspace(emin, emax, num)
ks = np.linspace(-0.5, 0.5, 2400, endpoint=False)
n1 = np.unique(R[:, 0])


def channels(k2, k3):
    ph = np.exp(2j * np.pi * (k2 * R[:, 1] + k3 * R[:, 2]))
    H1 = {int(n): np.einsum("r,rab->ab", ph[R[:, 0] == n], Hn[R[:, 0] == n]) for n in n1}
    bands = np.array([np.linalg.eigvalsh((lambda M: (M + M.conj().T) / 2)(
        sum(np.exp(2j * np.pi * n * k) * m for n, m in H1.items()))) for k in ks])
    nxt = np.roll(bands, -1, axis=0)
    return np.array([int((((bands - e) < 0) & ((nxt - e) >= 0)).sum()) for e in energies])


expected = np.mean([channels((j + sb) / nb, (l + sc) / nc) for j in range(nb) for l in range(nc)], axis=0)
t = np.load(tfile)
t = t.mean(axis=0) if t.ndim > 1 else t        # mean over the stored k-points
assert t.shape == expected.shape, f"shape mismatch: T {t.shape}, N {expected.shape}"
dev = np.abs(t - expected)
print(f"{num} energies from {emin} to {emax} eV, transverse grid {nb} x {nc}, shift ({sb}, {sc})")
print("fraction of energies with |T - N| < 0.05:", float((dev < 0.05).mean()))
print("max |T - N|:", float(dev.max()), "at E =", float(energies[dev.argmax()]))
print("E (eV)    T        N")
for i in range(0, num, 10):
    print(f"{energies[i]:8.3f} {t[i]:8.4f} {expected[i]:8.4f}")
