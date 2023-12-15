import numpy as np
from scipy.special import hankel1, j0, j1


def poisson2d(L, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        res = (1 - j0(L * s) - L * s * np.log(L) * j1(L * s)) / s**2
    res[s == 0] = (1 - 2 * np.log(L)) * L**2 / 4
    return res


def poisson3d(L, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        res = 2 * (np.sin(L * s / 2) / s) ** 2
    res[s == 0] = L**2 / 2
    return res


def helmholtz2d(L, k, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        res = (
            1
            + (1j * np.pi * L * s / 2) * hankel1(0, L * k) * j1(L * s)
            - (1j * np.pi * L * k / 2) * hankel1(1, L * k) * j0(L * s)
        ) / (s**2 - k**2)
    res[s == k] = (
        1j * np.pi * L**2
        * (j0(L * k) * hankel1(0, L * k) + j1(L * k) * hankel1(1, L * k))
        / 4
    )
    return res


def helmholtz3d(L, k, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        res = (1 - np.exp(1j * L * k) * (np.cos(L * s) - 1j * k / s * np.sin(L * s))) / (s**2 - k**2)
    res[s == k] = (1 - np.exp(2j * k * L) + 2j * k * L) / (4 * k**2)
    res[s == 0] = (-1 + np.exp(1j * k * L) * (1 - 1j * k * L)) / k**2
    return res


def convected_helmholtz2d(L, k, kx, ky, ma):
    beta2 = 1 / (1 - ma**2)
    kmod = k * beta2
    s = np.sqrt((kx + kmod * ma) ** 2 + ky**2)
    return beta2 * helmholtz2d(L, kmod, s)
