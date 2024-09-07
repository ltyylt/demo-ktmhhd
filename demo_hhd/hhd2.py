import numpy as np
import scipy.fft as fft
from scipy.special import j0, j1


class HHD2:
    def __init__(self, length, N):
        self.length = length
        self.N = N
        self.h = length / N
        trunc_radius = 1.5 * length
        pad_N = int(np.ceil(2.5 * N))
        assert trunc_radius > np.sqrt(2) * length

        x = np.linspace(-length / 2, length / 2, N, endpoint=False)
        k = fft.fftfreq(pad_N, self.h) * 2 * np.pi
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        KX, KY = np.meshgrid(k, k, indexing="ij")

        s = np.sqrt(KX**2 + KY**2)
        R = trunc_radius
        with np.errstate(divide="ignore", invalid="ignore"):
            green_hat = (1 - j0(R * s) - R * s * np.log(R) * j1(R * s)) / s**2
        green_hat[s == 0] = (1 - 2 * np.log(R)) * R**2 / 4

        def toeplitz(green):
            temp = fft.ifftshift(fft.ifft2(green, workers=-1))
            c = (pad_N + 1) // 2
            return fft.fft2(temp[c - self.N : c + self.N, c - self.N : c + self.N], workers=-1)

        self.green = toeplitz(green_hat)
        self.dx_green = toeplitz(1j * KX * green_hat)
        self.dy_green = toeplitz(1j * KY * green_hat)

        zeros = np.zeros_like(self.X)
        self.Potential = zeros.copy()
        self.Stream = zeros.copy()
        self.UXIrrot = zeros.copy()
        self.UYIrrot = zeros.copy()
        self.UXStream = zeros.copy()
        self.UYStream = zeros.copy()

    def convolve(self, green_toeplitz, source):
        ret = fft.ifft2(
            green_toeplitz * fft.fft2(source, s=(2 * self.N, 2 * self.N), workers=-1),
            workers=-1,
        )
        return ret[self.N :, self.N :]

    def set_divergence(self, divergence):
        self.Potential = np.real(self.convolve(self.green, divergence))
        self.UXIrrot = np.real(self.convolve(self.dx_green, divergence))
        self.UYIrrot = np.real(self.convolve(self.dy_green, divergence))
        return self

    def set_vorticity(self, vorticity):
        self.Stream = np.real(self.convolve(self.green, vorticity))
        self.UXStream = np.real(self.convolve(self.dy_green, vorticity))
        self.UYStream = np.real(-self.convolve(self.dx_green, vorticity))
        return self

    @property
    def UX_Total(self):
        return self.UXIrrot + self.UXStream

    @property
    def UY_Total(self):
        return self.UYIrrot + self.UYStream

    @property
    def U_TotalMag(self):
        return np.sqrt(self.UX_Total**2 + self.UY_Total**2)
