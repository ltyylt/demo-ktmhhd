from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ktm_famous import poisson2d
from ktm_square import SquareKTM


def analytical(r, sigma):
    with np.errstate(divide='ignore', invalid='ignore'):
        ret = (expi(-r**2 / (2 * sigma**2)) - np.log(r**2)) / (4 * np.pi)
    ret[r == 0] = (np.euler_gamma - np.log(2 * sigma**2)) / (4 * np.pi)
    return ret


def solve(M, sigma=1):
    domainlen = 12 * sigma
    ktm = SquareKTM(
        domainlen,
        M,
        lambda R, kx, ky: poisson2d(R, np.sqrt(kx**2 + ky**2)),
    )
    x, y = ktm.X, ktm.Y
    x1d = x[:, 0]
    r = np.sqrt(x**2 + y**2)
    source = np.exp(-r**2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)

    full = ktm.primitive_convolve(source)
    opt = ktm.convolve(source)
    return x1d, r, full.real, opt.real


def main():
    sigma = 1
    m_list = [4, 8, 16, 32, 64, 128]
    errors = []
    profiles = {}

    for M in m_list:
        x1d, r, full, opt = solve(M, sigma)
        r1d = np.abs(x1d)
        line = M // 2
        href = x1d[1] - x1d[0]
        diff = np.linalg.norm(full - opt) * href
        rel = diff / (np.linalg.norm(full) * href)
        err = np.linalg.norm(opt[line, :] - analytical(r1d, sigma)) * href
        print(f'M={M:3d}, primitive-vs-KTM L2 = {diff:.3e}, rel = {rel:.3e}, profile error = {err:.6e}')
        errors.append(err)
        profiles[M] = (r1d, opt[line, :])

    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.2, 3.6))
    ax0.loglog(m_list, errors, 'o', ls='--')
    ax0.set_xlabel('grid number')
    ax0.set_ylabel(r'$L^2$ profile error')
    ax0.set_xticks(m_list)
    ax0.set_xticklabels([fr'${m}^2$' for m in m_list])

    r_plot = np.linspace(0, 6 * sigma, 257)
    ax1.plot(r_plot, analytical(r_plot, sigma), color='black', label='analytical')
    for M, mark in zip([4, 8, 16, 32], ['d', 'o', 's', '.']):
        r1d, u1d = profiles[M]
        ind = np.argsort(r1d)
        ax1.plot(r1d[ind][1:], u1d[ind][1:], mark, mfc='none', linestyle='None', label=fr'${M}^2$')
    ax1.set_xlabel(r'$r$')
    ax1.set_ylabel(r'$G_0\ast q$')
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(outdir / 'poisson2d_gaussian.pdf', transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
