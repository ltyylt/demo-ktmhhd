from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ktm_famous import helmholtz3d
from ktm_square import CubeKTM


def analytical(r, sigma, k):
    r = np.asarray(r, dtype=float)
    ret = np.empty_like(r, dtype=np.complex128)
    nonzero = r > 0

    z1 = (-1j * k * sigma**2 - r[nonzero]) / (np.sqrt(2) * sigma)
    z2 = (-1j * k * sigma**2 + r[nonzero]) / (np.sqrt(2) * sigma)
    ret[nonzero] = (
        np.exp(-k**2 * sigma**2 / 2)
        / (8 * np.pi * r[nonzero])
        * (np.exp(1j * k * r[nonzero]) * erfc(z1) - np.exp(-1j * k * r[nonzero]) * erfc(z2))
    )
    ret[~nonzero] = (
        1 / ((2 * np.pi) ** 1.5 * sigma)
        + 1j * k * np.exp(-k**2 * sigma**2 / 2) * erfc(-1j * k * sigma / np.sqrt(2)) / (4 * np.pi)
    )
    return ret


def solve(M, sigma=1, k=2.5):
    domainlen = 12 * sigma
    ktm = CubeKTM(
        domainlen,
        M,
        lambda R, kx, ky, kz: helmholtz3d(R, k, np.sqrt(kx**2 + ky**2 + kz**2)),
    )
    x, y, z = ktm.X, ktm.Y, ktm.Z
    x1d = x[:, 0, 0]
    r = np.sqrt(x**2 + y**2 + z**2)
    source = np.exp(-r**2 / (2 * sigma**2)) / ((2 * np.pi) ** 1.5 * sigma**3)

    full = ktm.primitive_convolve(source)
    opt = ktm.convolve(source)
    return x1d, full, opt


def main():
    sigma = 1
    k = 2.5
    m_list = [4, 8, 16, 32]
    errors = []
    profiles = {}

    for M in m_list:
        x1d, full, opt = solve(M, sigma, k)
        mid = M // 2
        r1d = x1d[mid:]
        href = x1d[1] - x1d[0]
        u1d = opt[mid:, mid, mid]
        mask = r1d <= 4 * sigma
        diff = np.linalg.norm(full - opt) * href
        rel = diff / (np.linalg.norm(full) * href)
        err = np.linalg.norm(u1d[mask] - analytical(r1d[mask], sigma, k)) * href
        print(f'M={M:3d}, primitive-vs-KTM L2 = {diff:.3e}, rel = {rel:.3e}, profile error = {err:.6e}')
        errors.append(err)
        profiles[M] = (r1d, u1d)

    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax0.loglog(m_list, errors, 'o', ls='--')
    ax0.set_xlabel('grid number')
    ax0.set_ylabel(r'$L^2$ profile error')
    ax0.set_xticks(m_list)
    ax0.set_xticklabels([fr'${m}^3$' for m in m_list])

    r_plot = np.linspace(0, 4 * sigma, 257)
    u_plot = 1e2 * analytical(r_plot, sigma, k)
    ax1.plot(r_plot, u_plot.real, color='black', lw=1.2, label='real analytical')
    ax1.plot(r_plot, u_plot.imag, color='black', lw=1.2, ls='--', label='imag analytical')
    for M, mark in zip(m_list, ['d', 'o', 's', '^']):
        r1d, u1d = profiles[M]
        mask = (r1d > 0) & (r1d <= 4 * sigma)
        ax1.plot(r1d[mask], 1e2 * u1d.real[mask], mark, mfc='none', linestyle='None')
        ax1.plot(r1d[mask], 1e2 * u1d.imag[mask], mark, mfc='none', linestyle='None')
    ax1.set_xlabel(r'$r$')
    ax1.set_ylabel(r'$10^2G_k\ast q$')
    ax1.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(outdir / 'helmholtz3d_gaussian.pdf', transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
