from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ktm_famous import poisson2d
from ktm_rect import RectKTM


def main():
    shape = (128, 96)
    lengths = (14.0, 9.0)
    ktm = RectKTM(
        lengths,
        shape,
        lambda R, kx, ky: poisson2d(R, np.sqrt(kx**2 + ky**2)),
    )

    x, y = ktm.X
    sigma = 0.9
    source = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)

    full = ktm.primitive_convolve(source)
    opt = ktm.convolve(source)

    h = np.sqrt((lengths[0] / shape[0]) * (lengths[1] / shape[1]))
    diff = np.linalg.norm(full - opt) * h
    rel = diff / (np.linalg.norm(full) * h)
    print(f'primitive-vs-KTM L2 = {diff:.3e}, rel = {rel:.3e}')

    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    pcm0 = ax0.pcolormesh(x, y, opt.real, shading='gouraud', cmap='viridis', rasterized=True)
    fig.colorbar(pcm0, ax=ax0, shrink=0.85)
    ax0.set_aspect('equal')
    ax0.set_title('rectangular KTM')
    ax0.set_xlabel(r'$x$')
    ax0.set_ylabel(r'$y$')

    pcm1 = ax1.pcolormesh(x, y, np.abs(full - opt), shading='gouraud', cmap='magma', rasterized=True)
    fig.colorbar(pcm1, ax=ax1, shrink=0.85)
    ax1.set_aspect('equal')
    ax1.set_title(r'$|u_{\rm full}-u_{\rm opt}|$')
    ax1.set_xlabel(r'$x$')
    ax1.set_ylabel(r'$y$')
    fig.tight_layout()
    fig.savefig(outdir / 'poisson2d_rect_gaussian.pdf', transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
