from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as fft

ROOT = Path(__file__).resolve().parents[1]


class VortexRing:
    def __init__(self, domainsize, meshsize, outradius=5, innerradius=1, Ma=0.125):
        L = 2 * domainsize
        self.N = meshsize
        self.h = L / meshsize
        trunc_radius = 1.8 * L
        pad_N = int(np.ceil(3.0 * meshsize))
        assert trunc_radius > np.sqrt(3) * L

        x = np.linspace(-L / 2, L / 2, meshsize, endpoint=False)
        k = fft.fftfreq(pad_N, self.h) * 2 * np.pi
        self.X, self.Y, self.Z = np.meshgrid(x, x, x, indexing='ij')
        KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')

        s = np.sqrt(KX**2 + KY**2 + KZ**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            green = 2 * (np.sin(trunc_radius * s / 2) / s) ** 2
        green[s == 0] = trunc_radius**2 / 2

        def toeplitz(green_hat):
            temp = fft.ifftshift(fft.ifftn(green_hat, workers=-1))
            c = (pad_N + 1) // 2
            return fft.fftn(
                temp[c - self.N:c + self.N, c - self.N:c + self.N, c - self.N:c + self.N],
                workers=-1,
            )

        def prepared(mult):
            return toeplitz(mult * green)

        dx_green = prepared(1j * KX)
        dy_green = prepared(1j * KY)
        dz_green = prepared(1j * KZ)

        r = np.sqrt(self.X**2 + self.Y**2)
        ss = np.sqrt((r - outradius) ** 2 + self.Z**2) / innerradius
        omega_theta = np.exp(-1.25643 * ss**2) * (2 * 1.25643 + 1) * Ma / innerradius
        with np.errstate(divide='ignore', invalid='ignore'):
            self.VortX = -omega_theta * self.Y / r
            self.VortY = omega_theta * self.X / r
        self.VortX[r == 0] = 0
        self.VortY[r == 0] = 0
        self.VortZ = np.zeros_like(self.X)

        self.U = np.real(self.convolve(dz_green, -self.VortY))
        self.V = np.real(self.convolve(dz_green, self.VortX))
        self.W = np.real(self.convolve(dx_green, self.VortY) - self.convolve(dy_green, self.VortX))

        dxx_green = prepared(-KX * KX)
        dxy_green = prepared(-KX * KY)
        dxz_green = prepared(-KX * KZ)
        dyy_green = prepared(-KY * KY)
        dyz_green = prepared(-KY * KZ)
        dzz_green = prepared(-KZ * KZ)

        self.DUDX = np.real(self.convolve(dxz_green, -self.VortY))
        self.DUDY = np.real(self.convolve(dyz_green, -self.VortY))
        self.DUDZ = np.real(self.convolve(dzz_green, -self.VortY))
        self.DVDX = np.real(self.convolve(dxz_green, self.VortX))
        self.DVDY = np.real(self.convolve(dyz_green, self.VortX))
        self.DVDZ = np.real(self.convolve(dzz_green, self.VortX))
        self.DWDX = np.real(self.convolve(dxx_green, self.VortY) - self.convolve(dxy_green, self.VortX))
        self.DWDY = np.real(self.convolve(dxy_green, self.VortY) - self.convolve(dyy_green, self.VortX))
        self.DWDZ = np.real(self.convolve(dxz_green, self.VortY) - self.convolve(dyz_green, self.VortX))

    def convolve(self, green_toeplitz, source):
        ret = fft.ifftn(
            green_toeplitz * fft.fftn(source, s=(2 * self.N, 2 * self.N, 2 * self.N), workers=-1),
            workers=-1,
        )
        return ret[self.N:, self.N:, self.N:]


def main():
    ring = VortexRing(10, 64, outradius=4, innerradius=1, Ma=0.125)
    mid = ring.X.shape[0] // 2
    speed = np.sqrt(ring.U**2 + ring.V**2 + ring.W**2)

    print(f'max |u| = {speed.max():.6e}')
    print(f'max |omega| = {np.sqrt(ring.VortX**2 + ring.VortY**2 + ring.VortZ**2).max():.6e}')

    outdir = ROOT / 'outputs'
    outdir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    slice_speed = np.sqrt(ring.V[mid, :, :] ** 2 + ring.W[mid, :, :] ** 2)
    lines = ax.streamplot(
        ring.Y[mid, :, :].T,
        ring.Z[mid, :, :].T,
        ring.V[mid, :, :].T,
        ring.W[mid, :, :].T,
        color=slice_speed.T,
        cmap='brg',
        density=4.5,
        arrowsize=0.8,
        linewidth=1.0,
    )
    fig.colorbar(lines.lines, ax=ax)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$y$')
    ax.set_ylabel(r'$z$')
    fig.tight_layout()
    fig.savefig(outdir / 'vortex_ring_3d_slice.pdf', transparent=True, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
