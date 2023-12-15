from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ktm_famous import convected_helmholtz2d
from ktm_square import SquareKTM


def manufactured_source(x, y, sigma, k0, Ma):
    beta2 = 1 / (1 - Ma**2)
    kmod = k0 * beta2
    alpha = kmod * Ma
    r2 = x**2 + y**2
    target = np.exp(-r2 / (2 * sigma**2))
    source = (
        2 / sigma**2
        - r2 / sigma**4
        + 2j * alpha * x / sigma**2
        + alpha**2
        - kmod**2
    ) * target / beta2
    return source, target


def main():
    L = 32
    N = 192
    wavelen = 4
    Ma = 0.5
    sigma = 1.2
    k0 = 2 * np.pi / wavelen

    ktm = SquareKTM(
        L,
        N,
        lambda R, kx, ky: convected_helmholtz2d(R, k0, kx, ky, Ma),
    )
    x, y = ktm.X, ktm.Y
    source, target = manufactured_source(x, y, sigma, k0, Ma)

    full = ktm.primitive_convolve(source)
    opt = ktm.convolve(source)

    diff = full - opt
    err = opt - target
    full_l2 = np.linalg.norm(diff) * ktm.h
    full_rel = full_l2 / (np.linalg.norm(full) * ktm.h)
    err_l2 = np.linalg.norm(err) * ktm.h
    err_rel = err_l2 / (np.linalg.norm(target) * ktm.h)
    print(f'primitive-vs-KTM L2 = {full_l2:.3e}, rel = {full_rel:.3e}')
    print(f'manufactured solution L2 error = {err_l2:.3e}, rel = {err_rel:.3e}')

    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)

    err_abs = np.abs(err)
    vmax = np.max(np.abs(target.real))
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(10.2, 3.4))
    pcm0 = ax0.pcolormesh(x, y, target.real, cmap='seismic', shading='gouraud', vmin=-vmax, vmax=vmax, rasterized=True)
    fig.colorbar(pcm0, ax=ax0, shrink=0.85)
    ax0.set_title('target')
    ax0.set_aspect('equal')
    ax0.set_xlabel(r'$x$')
    ax0.set_ylabel(r'$y$')

    pcm1 = ax1.pcolormesh(x, y, opt.real, cmap='seismic', shading='gouraud', vmin=-vmax, vmax=vmax, rasterized=True)
    fig.colorbar(pcm1, ax=ax1, shrink=0.85)
    ax1.set_title('KTM')
    ax1.set_aspect('equal')
    ax1.set_xlabel(r'$x$')
    ax1.set_ylabel(r'$y$')

    pcm2 = ax2.pcolormesh(x, y, err_abs, cmap='magma', shading='gouraud', rasterized=True)
    fig.colorbar(pcm2, ax=ax2, shrink=0.85)
    ax2.set_title(r'$|u_h-u|$')
    ax2.set_aspect('equal')
    ax2.set_xlabel(r'$x$')
    ax2.set_ylabel(r'$y$')

    fig.tight_layout()
    fig.savefig(outdir / 'convected_helmholtz2d_manufactured.pdf', transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
