from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hhd2 import HHD2

ROOT = Path(__file__).resolve().parents[1]


class LambOseen:
    alpha = 1.25643

    def __init__(self, U, L, center=(0, 0)):
        self.Center = center
        self.Umax = U
        self.Rmax = L

    def Velocity(self, x, y):
        r2 = (x - self.Center[0]) ** 2 + (y - self.Center[1]) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            base = (
                self.Umax
                * self.Rmax
                * (1 + 1 / (2 * self.alpha))
                * (1 - np.exp(-self.alpha * r2 / self.Rmax**2))
                / r2
            )
        base[np.isclose(r2, 0)] = 0
        base[np.isnan(base)] = 0
        return base * (self.Center[1] - y), base * (x - self.Center[0])

    def Vorticity(self, x, y):
        r2 = (x - self.Center[0]) ** 2 + (y - self.Center[1]) ** 2
        return (
            self.Umax
            * (2 * self.alpha + 1)
            / self.Rmax
            * np.exp(-self.alpha * r2 / self.Rmax**2)
        )


def tangential(ux, uy, x, y):
    r = np.sqrt(x**2 + y**2)
    ret = np.zeros_like(r)
    mask = r > 0
    ret[mask] = (-ux[mask] * y[mask] + uy[mask] * x[mask]) / r[mask]
    return ret


def radial_profile(values, r, bins=120):
    edge = np.linspace(0, r.max(), bins + 1)
    ind = np.digitize(r.ravel(), edge) - 1
    val = np.bincount(ind, weights=values.ravel(), minlength=bins + 1)
    cnt = np.bincount(ind, minlength=bins + 1)
    ret = np.zeros_like(val, dtype=float)
    ret[cnt > 0] = val[cnt > 0] / cnt[cnt > 0]
    return 0.5 * (edge[:-1] + edge[1:]), ret[:-1]


def main():
    length = 14
    N = 128
    sol = HHD2(length, N)
    vortex = LambOseen(1, 1)

    omega = vortex.Vorticity(sol.X, sol.Y)
    sol.set_vorticity(omega)
    ux_ref, uy_ref = vortex.Velocity(sol.X, sol.Y)

    r = np.sqrt(sol.X**2 + sol.Y**2)
    t_num = tangential(sol.UXStream, sol.UYStream, sol.X, sol.Y)
    t_ref = tangential(ux_ref, uy_ref, sol.X, sol.Y)
    r_prof, u_prof = radial_profile(t_num, r)
    _, u_ref_prof = radial_profile(t_ref, r)

    mask = r_prof <= length / 4
    err = np.linalg.norm((u_prof - u_ref_prof)[mask])
    print(f"radial profile error = {err:.6e}")

    outdir = ROOT / "outputs"
    outdir.mkdir(exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.2, 3.6))
    ax0.plot(r_prof, u_ref_prof, color="black", label="analytical")
    ax0.plot(r_prof, u_prof, "--", label="hhd2")
    ax0.set_xlabel(r"$r$")
    ax0.set_ylabel(r"$u_\theta$")
    ax0.legend(fontsize=8)

    ax1.semilogy(r_prof[mask], np.abs(u_prof[mask] - u_ref_prof[mask]))
    ax1.set_xlabel(r"$r$")
    ax1.set_ylabel(r"$|u_\theta^h-u_\theta|$")
    fig.tight_layout()
    fig.savefig(outdir / "lamb_oseen_2d.pdf", transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
