from typing import Callable

import numpy as np
import scipy.fft as fft


class SquareKTM:
    def __init__(
        self,
        length: float,
        N: int,
        green_fourier: Callable,
        trunc_ratio=1.5,
        pad_ratio=2.5,
    ):
        length = float(length)
        self.N = int(N)
        self.h = length / self.N
        assert trunc_ratio > np.sqrt(2)
        assert pad_ratio >= trunc_ratio + 1
        trunc_radius = trunc_ratio * length

        x = np.linspace(-length / 2, length / 2, self.N, endpoint=False)
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")

        pad_N = int(np.ceil(pad_ratio * self.N))
        ke = fft.fftfreq(pad_N, self.h) * 2 * np.pi
        KXe, KYe = np.meshgrid(ke, ke, indexing="ij")
        self.green_hat_primitive = green_fourier(trunc_radius, KXe, KYe)

        green = fft.ifftshift(fft.ifft2(self.green_hat_primitive, workers=-1))
        c = (pad_N + 1) // 2
        green = green[c - self.N : c + self.N, c - self.N : c + self.N]
        self.green_toeplitz = fft.fft2(green, workers=-1)

    def primitive_convolve(self, source):
        return fft.ifft2(
            self.green_hat_primitive
            * fft.fft2(source, s=self.green_hat_primitive.shape, workers=-1),
            workers=-1,
        )[: self.N, : self.N]

    def convolve(self, source):
        return fft.ifft2(
            self.green_toeplitz
            * fft.fft2(source, s=(2 * self.N, 2 * self.N), workers=-1),
            workers=-1,
        )[self.N :, self.N :]


class CubeKTM:
    def __init__(
        self, length, N, green_fourier: Callable, trunc_ratio=1.8, pad_ratio=3.0
    ):
        length = float(length)
        self.N = int(N)
        self.h = length / self.N
        assert trunc_ratio > np.sqrt(3)
        assert pad_ratio >= trunc_ratio + 1
        trunc_radius = trunc_ratio * length

        x = np.linspace(-length / 2, length / 2, self.N, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(x, x, x, indexing="ij")

        pad_N = int(np.ceil(pad_ratio * self.N))
        ke = fft.fftfreq(pad_N, self.h) * 2 * np.pi
        KXe, KYe, KZe = np.meshgrid(ke, ke, ke, indexing="ij")
        self.green_hat_primitive = green_fourier(trunc_radius, KXe, KYe, KZe)

        green = fft.ifftshift(fft.ifftn(self.green_hat_primitive, workers=-1))
        c = (pad_N + 1) // 2
        green = green[
            c - self.N : c + self.N, c - self.N : c + self.N, c - self.N : c + self.N
        ]
        self.green_toeplitz = fft.fftn(green, workers=-1)

    def primitive_convolve(self, source):
        return fft.ifftn(
            self.green_hat_primitive
            * fft.fftn(source, s=self.green_hat_primitive.shape, workers=-1),
            workers=-1,
        )[: self.N, : self.N, : self.N]

    def convolve(self, source):
        return fft.ifftn(
            self.green_toeplitz
            * fft.fftn(source, s=(2 * self.N, 2 * self.N, 2 * self.N), workers=-1),
            workers=-1,
        )[self.N :, self.N :, self.N :]
