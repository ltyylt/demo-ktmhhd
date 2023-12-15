from typing import Callable

import numpy as np
import scipy.fft as fft


class RectKTM:
    def __init__(self, lengths, shape, green_fourier: Callable):
        lengths = tuple(float(length) for length in lengths)
        self.shape = tuple(int(n) for n in shape)
        assert len(lengths) == len(self.shape)
        assert len(self.shape) in (2, 3)

        self.h = tuple(length / n for length, n in zip(lengths, self.shape))
        trunc_radius = np.sqrt(sum(length**2 for length in lengths))

        axes = [
            np.linspace(-length / 2, length / 2, n, endpoint=False)
            for length, n in zip(lengths, self.shape)
        ]
        self.X = np.meshgrid(*axes, indexing="ij")

        pad_shape = tuple(
            int(np.ceil((length + trunc_radius) / h))
            for length, h in zip(lengths, self.h)
        )
        ke = [fft.fftfreq(n, h) * 2 * np.pi for n, h in zip(pad_shape, self.h)]
        K = np.meshgrid(*ke, indexing="ij")
        self.green_hat_primitive = green_fourier(trunc_radius, *K)

        green = fft.ifftshift(fft.ifftn(self.green_hat_primitive, workers=-1))
        c = tuple((n + 1) // 2 for n in pad_shape)
        cut = tuple(slice(ci - ni, ci + ni) for ci, ni in zip(c, self.shape))
        green = green[cut]
        self.green_toeplitz = fft.fftn(green, workers=-1)

    def primitive_convolve(self, source):
        cut = tuple(slice(0, n) for n in self.shape)
        return fft.ifftn(
            self.green_hat_primitive
            * fft.fftn(source, s=self.green_hat_primitive.shape, workers=-1),
            workers=-1,
        )[cut]

    def convolve(self, source):
        conv_shape = tuple(2 * n for n in self.shape)
        cut = tuple(slice(n, None) for n in self.shape)
        return fft.ifftn(
            self.green_toeplitz * fft.fftn(source, s=conv_shape, workers=-1),
            workers=-1,
        )[cut]
