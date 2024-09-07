from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.path import Path as MplPath
from scipy.linalg import solve

from hhd2 import HHD2

plt.rc("font", size=12)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class NACAInverseResult:
    coeffs: np.ndarray
    boundary_constant: float
    xi: np.ndarray
    divergence_source: np.ndarray
    stream: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    boundary_residual_l2: float
    boundary_normal_residual_l2: float
    boundary_normal_residual_max: float
    kutta_residual_abs: float
    circulation: float


def _unit_vector(vec: tuple[float, float]) -> tuple[float, float]:
    vx, vy = vec
    nrm = math.hypot(vx, vy)
    if nrm == 0.0:
        raise ValueError("zero vector cannot be normalized")
    return vx / nrm, vy / nrm


class NACAInverseDesigner:
    """
    Build the scattered field from two non-redundant source families:

    1. Zero-net compact divergence blobs on inner offset curves. These act as a
       smooth interior source method for enforcing no-penetration.
    2. One compact positive vorticity band on the camber line. This is the only
       circulation degree of freedom and is selected by Kutta-type constraints.

    The exterior field is harmonic because all divergence and vorticity are
    confined strictly inside the airfoil.
    """

    def __init__(
        self,
        solver: HHD2,
        m: float = 0.02,
        p: float = 0.4,
        t: float = 0.12,
        chord: float = 1.0,
        xshift: float = -0.2,
        yshift: float = 0.0,
        tilt_deg: float = 0.0,
    ) -> None:
        self.solver = solver
        self.m = m
        self.p = p
        self.t = t
        self.chord = chord
        self.xshift = xshift
        self.yshift = yshift
        self.tilt_deg = tilt_deg
        self.last_diagnostics: dict[str, float] = {}

    def _rotation_center(self) -> tuple[float, float]:
        return self.xshift + 0.25 * self.chord, self.yshift

    def _rotate_points(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = math.radians(self.tilt_deg)
        if abs(angle) <= 1e-15:
            return x, y
        xc, yc = self._rotation_center()
        c = math.cos(angle)
        s = math.sin(angle)
        xr = x - xc
        yr = y - yc
        return xc + c * xr - s * yr, yc + s * xr + c * yr

    def _rotate_vectors(self, vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = math.radians(self.tilt_deg)
        if abs(angle) <= 1e-15:
            return vx, vy
        c = math.cos(angle)
        s = math.sin(angle)
        return c * vx - s * vy, s * vx + c * vy

    @staticmethod
    def _bump_1d(s: np.ndarray) -> np.ndarray:
        out = np.zeros_like(s, dtype=float)
        mask = np.abs(s) < 1.0
        z = s[mask]
        out[mask] = np.exp(-1.0 / (1.0 - z**2))
        return out

    def camber_half_thickness(self, xhat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.m
        p = self.p
        t = self.t

        yc = np.empty_like(xhat)
        dyc = np.empty_like(xhat)
        mask1 = xhat <= p
        mask2 = ~mask1

        yc[mask1] = m / p**2 * (2.0 * p * xhat[mask1] - xhat[mask1] ** 2)
        dyc[mask1] = 2.0 * m / p**2 * (p - xhat[mask1])

        yc[mask2] = m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * xhat[mask2] - xhat[mask2] ** 2)
        dyc[mask2] = 2.0 * m / (1.0 - p) ** 2 * (p - xhat[mask2])

        yt = 5.0 * t * (
            0.2969 * np.sqrt(np.maximum(xhat, 0.0))
            - 0.1260 * xhat
            - 0.3516 * xhat**2
            + 0.2843 * xhat**3
            - 0.1036 * xhat**4
        )
        return yc, dyc, yt

    def geometry(self, n_surface: int = 801) -> dict[str, np.ndarray | tuple[float, float]]:
        beta = np.linspace(0.0, np.pi, n_surface)
        xhat = 0.5 * (1.0 - np.cos(beta))
        yc_hat, dyc_hat, yt_hat = self.camber_half_thickness(xhat)
        theta = np.arctan(dyc_hat)

        xu_hat = xhat - yt_hat * np.sin(theta)
        yu_hat = yc_hat + yt_hat * np.cos(theta)
        xl_hat = xhat + yt_hat * np.sin(theta)
        yl_hat = yc_hat - yt_hat * np.cos(theta)

        xu = self.xshift + self.chord * xu_hat
        yu = self.yshift + self.chord * yu_hat
        xl = self.xshift + self.chord * xl_hat
        yl = self.yshift + self.chord * yl_hat

        xu, yu = self._rotate_points(xu, yu)
        xl, yl = self._rotate_points(xl, yl)

        xb = np.concatenate([xu[::-1], xl[1:]])
        yb = np.concatenate([yu[::-1], yl[1:]])

        eps = max(4, n_surface // 80)
        te_tangent_upper = _unit_vector((xu[-1] - xu[-1 - eps], yu[-1] - yu[-1 - eps]))
        te_tangent_lower = _unit_vector((xl[-1] - xl[-1 - eps], yl[-1] - yl[-1 - eps]))

        return {
            "xhat": xhat,
            "yc_hat": yc_hat,
            "dyc_hat": dyc_hat,
            "yt_hat": yt_hat,
            "xu": xu,
            "yu": yu,
            "xl": xl,
            "yl": yl,
            "xb": xb,
            "yb": yb,
            "te_upper": (float(xu[-1]), float(yu[-1])),
            "te_lower": (float(xl[-1]), float(yl[-1])),
            "te_tangent_upper": te_tangent_upper,
            "te_tangent_lower": te_tangent_lower,
        }

    def _interp_field(self, field: np.ndarray, xp: np.ndarray, yp: np.ndarray) -> np.ndarray:
        x1d = self.solver.X[:, 0]
        y1d = self.solver.Y[0, :]

        xp = np.asarray(xp)
        yp = np.asarray(yp)
        if np.any(xp < x1d[0]) or np.any(xp > x1d[-1]) or np.any(yp < y1d[0]) or np.any(yp > y1d[-1]):
            raise ValueError("interpolation point lies outside the hhd2 grid")

        ix = np.searchsorted(x1d, xp, side='right') - 1
        iy = np.searchsorted(y1d, yp, side='right') - 1
        ix = np.clip(ix, 0, x1d.size - 2)
        iy = np.clip(iy, 0, y1d.size - 2)

        x0 = x1d[ix]
        x1 = x1d[ix + 1]
        y0 = y1d[iy]
        y1 = y1d[iy + 1]
        tx = (xp - x0) / (x1 - x0)
        ty = (yp - y0) / (y1 - y0)

        f00 = field[ix, iy]
        f10 = field[ix + 1, iy]
        f01 = field[ix, iy + 1]
        f11 = field[ix + 1, iy + 1]
        return (
            (1.0 - tx) * (1.0 - ty) * f00
            + tx * (1.0 - ty) * f10
            + (1.0 - tx) * ty * f01
            + tx * ty * f11
        )

    def _uniform_stream(self, Uinf: float, alpha_deg: float) -> tuple[np.ndarray, float, float]:
        alpha = math.radians(alpha_deg)
        ux = Uinf * math.cos(alpha)
        uy = Uinf * math.sin(alpha)
        psi = self.solver.Y * ux - self.solver.X * uy
        return psi, ux, uy

    def _boundary_sample(self, geom: dict[str, np.ndarray | tuple[float, float]], n_boundary: int) -> tuple[np.ndarray, np.ndarray]:
        xb_full = np.asarray(geom["xb"])
        yb_full = np.asarray(geom["yb"])
        ds = np.sqrt(np.diff(xb_full) ** 2 + np.diff(yb_full) ** 2)
        s = np.zeros_like(xb_full)
        s[1:] = np.cumsum(ds)
        sq = (np.arange(n_boundary) + 0.5) * s[-1] / n_boundary
        xb = np.interp(sq, s, xb_full)
        yb = np.interp(sq, s, yb_full)
        return xb, yb

    def _boundary_weights(
        self,
        xb: np.ndarray,
        yb: np.ndarray,
        edge_weight_floor: float,
        edge_weight_power: float,
    ) -> np.ndarray:
        if not (0.0 < edge_weight_floor <= 1.0):
            raise ValueError("edge_weight_floor must lie in (0, 1]")
        ds = np.sqrt(np.diff(xb) ** 2 + np.diff(yb) ** 2)
        s = np.zeros_like(xb)
        s[1:] = np.cumsum(ds)
        if s[-1] > 0.0:
            s /= s[-1]
        edge_shape = np.sin(np.pi * s)
        weights = edge_weight_floor + (1.0 - edge_weight_floor) * np.power(np.clip(edge_shape, 1e-8, None), edge_weight_power)
        return weights

    def _inside_airfoil_mask(self, geom: dict[str, np.ndarray | tuple[float, float]]) -> np.ndarray:
        poly = np.column_stack([np.asarray(geom["xb"]), np.asarray(geom["yb"])])
        path = MplPath(poly)
        pts = np.column_stack([self.solver.X.ravel(), self.solver.Y.ravel()])
        return path.contains_points(pts).reshape(self.solver.X.shape)

    def _tail_points(
        self,
        geom: dict[str, np.ndarray | tuple[float, float]],
        offset_index: int = 12,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        xu = np.asarray(geom["xu"])
        yu = np.asarray(geom["yu"])
        xl = np.asarray(geom["xl"])
        yl = np.asarray(geom["yl"])
        iu = max(0, xu.size - 1 - offset_index)
        il = max(0, xl.size - 1 - offset_index)
        y_up = (float(xu[iu]), float(yu[iu]))
        y_lo = (float(xl[il]), float(yl[il]))
        t_up = _unit_vector((xu[-1] - xu[iu], yu[-1] - yu[iu]))
        t_lo = _unit_vector((xl[-1] - xl[il], yl[-1] - yl[il]))
        return y_up, y_lo, t_up, t_lo

    def _curve_parameter(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
        s = np.zeros_like(x)
        s[1:] = np.cumsum(ds)
        if s[-1] > 0.0:
            s /= s[-1]
        return s

    def _surface_frames(
        self,
        xhat: np.ndarray,
        upper: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yc_hat, dyc_hat, yt_hat = self.camber_half_thickness(xhat)
        theta = np.arctan(dyc_hat)

        xu_hat = xhat - yt_hat * np.sin(theta)
        yu_hat = yc_hat + yt_hat * np.cos(theta)
        xl_hat = xhat + yt_hat * np.sin(theta)
        yl_hat = yc_hat - yt_hat * np.cos(theta)

        dxu_hat = np.gradient(xu_hat, xhat)
        dyu_hat = np.gradient(yu_hat, xhat)
        dxl_hat = np.gradient(xl_hat, xhat)
        dyl_hat = np.gradient(yl_hat, xhat)

        if upper:
            xh = xu_hat
            yh = yu_hat
            txh = dxu_hat
            tyh = dyu_hat
        else:
            xh = xl_hat
            yh = yl_hat
            txh = dxl_hat
            tyh = dyl_hat

        normt = np.sqrt(txh**2 + tyh**2)
        tx = txh / normt
        ty = tyh / normt
        nx = -ty
        ny = tx
        if upper:
            nx = -nx
            ny = -ny

        x = self.xshift + self.chord * xh
        y = self.yshift + self.chord * yh
        x, y = self._rotate_points(x, y)
        tx, ty = self._rotate_vectors(tx, ty)
        nx, ny = self._rotate_vectors(nx, ny)
        return x, y, tx, ty, nx, ny

    def _camber_frames(
        self,
        xhat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yc_hat, dyc_hat, _ = self.camber_half_thickness(xhat)
        tx = np.ones_like(xhat)
        ty = dyc_hat.copy()
        normt = np.sqrt(tx**2 + ty**2)
        tx /= normt
        ty /= normt
        nx = -ty
        ny = tx
        x = self.xshift + self.chord * xhat
        y = self.yshift + self.chord * yc_hat
        x, y = self._rotate_points(x, y)
        tx, ty = self._rotate_vectors(tx, ty)
        nx, ny = self._rotate_vectors(nx, ny)
        return x, y, tx, ty, nx, ny

    def _interior_blob(
        self,
        xc: float,
        yc: float,
        tx: float,
        ty: float,
        nx: float,
        ny: float,
        tang_half_width: float,
        norm_half_width: float,
        inside_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        dx = self.solver.length / self.solver.X.shape[0]
        tang_cur = tang_half_width
        norm_cur = norm_half_width
        for _ in range(18):
            rx = self.solver.X - xc
            ry = self.solver.Y - yc
            s_loc = (rx * tx + ry * ty) / tang_cur
            n_loc = (rx * nx + ry * ny) / norm_cur
            phi = self._bump_1d(s_loc) * self._bump_1d(n_loc)
            if not np.any((phi > 1e-12) & (~inside_mask)):
                mass = float(np.sum(phi) * dx * dx)
                if mass <= 1e-14:
                    raise ValueError("compact blob has vanishing support on the hhd2 grid")
                return phi, tang_cur, norm_cur, mass
            tang_cur *= 0.9
            norm_cur *= 0.9
        raise ValueError("unable to fit a compact blob inside the airfoil")

    def _surface_atoms(
        self,
        n_basis: int,
        x_margin: float,
        tang_scale: float,
        norm_scale: float,
        inside_mask: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        xhat_nodes = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_basis + 2)[1:-1]))
        xhat_nodes = x_margin + (1.0 - 2.0 * x_margin) * xhat_nodes
        _, _, yt_hat = self.camber_half_thickness(xhat_nodes)
        dx = self.solver.length / self.solver.X.shape[0]

        atoms_upper: list[np.ndarray] = []
        atoms_lower: list[np.ndarray] = []
        for upper in [True, False]:
            xs, ys, txs, tys, nxs, nys = self._surface_frames(xhat_nodes, upper=upper)
            s_nodes = self._curve_parameter(xs, ys)
            target_list = atoms_upper if upper else atoms_lower

            for j in range(len(xhat_nodes)):
                if j == 0:
                    ds = s_nodes[1] - s_nodes[0]
                elif j == len(xhat_nodes) - 1:
                    ds = s_nodes[-1] - s_nodes[-2]
                else:
                    ds = 0.5 * (s_nodes[j + 1] - s_nodes[j - 1])
                ds = max(ds, 1e-6)

                half_thickness = max(self.chord * yt_hat[j], 5.0 * dx)
                tang_half = max(tang_scale * self.chord * ds, 2.5 * dx)
                tang_half = min(tang_half, 0.12 * self.chord)
                norm_half = max(min(norm_scale * half_thickness, 0.18 * half_thickness), 1.6 * dx)
                inward = min(max(3.5 * norm_half, 2.5 * dx), 0.45 * half_thickness)

                xc = float(xs[j] + inward * nxs[j])
                yc = float(ys[j] + inward * nys[j])
                phi, _, _, mass = self._interior_blob(
                    xc=xc,
                    yc=yc,
                    tx=float(txs[j]),
                    ty=float(tys[j]),
                    nx=float(nxs[j]),
                    ny=float(nys[j]),
                    tang_half_width=tang_half,
                    norm_half_width=norm_half,
                    inside_mask=inside_mask,
                )
                target_list.append(phi / mass)
        return atoms_upper, atoms_lower

    def _circulation_atoms(
        self,
        n_basis: int,
        x_margin: float,
        tang_scale: float,
        norm_scale: float,
        inside_mask: np.ndarray,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        xhat_nodes = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_basis + 2)[1:-1]))
        xhat_nodes = max(x_margin, 0.08) + (1.0 - 2.0 * max(x_margin, 0.08)) * xhat_nodes
        xs, ys, txs, tys, nxs, nys = self._camber_frames(xhat_nodes)
        _, _, yt_hat = self.camber_half_thickness(xhat_nodes)
        s_nodes = self._curve_parameter(xs, ys)
        dx = self.solver.length / self.solver.X.shape[0]

        atoms: list[np.ndarray] = []
        for j in range(len(xhat_nodes)):
            if j == 0:
                ds = s_nodes[1] - s_nodes[0]
            elif j == len(xhat_nodes) - 1:
                ds = s_nodes[-1] - s_nodes[-2]
            else:
                ds = 0.5 * (s_nodes[j + 1] - s_nodes[j - 1])
            ds = max(ds, 1e-6)

            half_thickness = max(self.chord * yt_hat[j], 5.0 * dx)
            tang_half = max(1.15 * tang_scale * self.chord * ds, 2.5 * dx)
            tang_half = min(tang_half, 0.16 * self.chord)
            norm_half = max(min(2.5 * norm_scale * half_thickness, 0.25 * half_thickness), 1.6 * dx)
            phi, _, _, mass = self._interior_blob(
                xc=float(xs[j]),
                yc=float(ys[j]),
                tx=float(txs[j]),
                ty=float(tys[j]),
                nx=float(nxs[j]),
                ny=float(nys[j]),
                tang_half_width=tang_half,
                norm_half_width=norm_half,
                inside_mask=inside_mask,
            )
            atoms.append(phi / mass)
        return atoms, xhat_nodes

    def build_basis(
        self,
        n_basis: int = 42,
        x_margin: float = 0.04,
        tang_scale: float = 0.75,
        norm_scale: float = 0.08,
        n_tail_modes: int = 3,
        tail_start: float = 0.72,
    ) -> list[dict[str, object]]:
        if n_basis < 3:
            raise ValueError("need at least three surface nodes per side")

        geom = self.geometry()
        inside_mask = self._inside_airfoil_mask(geom)
        upper_atoms, lower_atoms = self._surface_atoms(
            n_basis=n_basis,
            x_margin=x_margin,
            tang_scale=tang_scale,
            norm_scale=norm_scale,
            inside_mask=inside_mask,
        )
        modes: list[dict[str, object]] = []

        for j in range(len(upper_atoms) - 1):
            modes.append(
                {
                    "kind": "div",
                    "family": "upper",
                    "phi": upper_atoms[j + 1] - upper_atoms[j],
                }
            )
        for j in range(len(lower_atoms) - 1):
            modes.append(
                {
                    "kind": "div",
                    "family": "lower",
                    "phi": lower_atoms[j + 1] - lower_atoms[j],
                }
            )
        modes.append(
            {
                "kind": "div",
                "family": "balance",
                "phi": sum(upper_atoms) / len(upper_atoms) - sum(lower_atoms) / len(lower_atoms),
            }
        )
        circ_atoms, xhat_circ = self._circulation_atoms(
            n_basis=n_basis,
            x_margin=x_margin,
            tang_scale=tang_scale,
            norm_scale=norm_scale,
            inside_mask=inside_mask,
        )
        circ = sum(circ_atoms) / len(circ_atoms)
        dx = self.solver.length / self.solver.X.shape[0]
        total = float(np.sum(circ) * dx * dx)
        if abs(total) <= 1e-14:
            raise ValueError("circulation mode has vanishing integral")
        modes.append(
            {
                "kind": "vort",
                "family": "circ",
                "phi": circ / total,
            }
        )
        if n_tail_modes > 0:
            i0 = int(np.searchsorted(xhat_circ, tail_start))
            tail_idx = np.linspace(i0, len(circ_atoms) - 2, n_tail_modes, dtype=int)
            used: set[int] = set()
            for j in tail_idx:
                if j in used:
                    continue
                used.add(j)
                modes.append(
                    {
                        "kind": "vort",
                        "family": "tail",
                        "index": int(j),
                        "phi": circ_atoms[j + 1] - circ_atoms[j],
                    }
                )
        return modes

    def solve(
        self,
        Uinf: float = 1.0,
        alpha_deg: float = 0.0,
        n_basis: int = 42,
        n_boundary: int = 480,
        lam: float = 1e-6,
        x_margin: float = 0.04,
        tang_scale: float = 0.75,
        norm_scale: float = 0.08,
        te_offset_index: int = 10,
        kutta_weight: float = 120.0,
        div_penalty: float = 1.0,
        vort_penalty: float = 0.2,
        smooth_weight: float = 0.0,
        n_tail_modes: int = 3,
        tail_start: float = 0.72,
        edge_weight_floor: float = 0.8,
        edge_weight_power: float = 0.8,
        tail_vort_penalty: float = 0.2,
    ) -> NACAInverseResult:
        geom = self.geometry()
        basis = self.build_basis(
            n_basis=n_basis,
            x_margin=x_margin,
            tang_scale=tang_scale,
            norm_scale=norm_scale,
            n_tail_modes=n_tail_modes,
            tail_start=tail_start,
        )
        n_total = len(basis)

        psi_inf, ux_inf, uy_inf = self._uniform_stream(Uinf=Uinf, alpha_deg=alpha_deg)
        xb, yb = self._boundary_sample(geom, n_boundary=n_boundary)

        dxb = np.gradient(xb)
        dyb = np.gradient(yb)
        ds_b = np.sqrt(dxb**2 + dyb**2)
        tx_b = dxb / ds_b
        ty_b = dyb / ds_b
        nx_b = -ty_b
        ny_b = tx_b
        boundary_weights = self._boundary_weights(
            xb=xb,
            yb=yb,
            edge_weight_floor=edge_weight_floor,
            edge_weight_power=edge_weight_power,
        )

        A = np.zeros((n_boundary, n_total), dtype=float)
        stream_basis: list[np.ndarray] = []
        ux_basis: list[np.ndarray] = []
        uy_basis: list[np.ndarray] = []

        for j, basis_j in enumerate(basis):
            phi = basis_j["phi"]
            if basis_j["kind"] == "div":
                self.solver.set_divergence(phi)
                psi_j = np.zeros_like(self.solver.X)
                ux_j = self.solver.UXIrrot.copy()
                uy_j = self.solver.UYIrrot.copy()
            else:
                self.solver.set_vorticity(phi)
                psi_j = self.solver.Stream.copy()
                ux_j = self.solver.UXStream.copy()
                uy_j = self.solver.UYStream.copy()
            stream_basis.append(psi_j)
            ux_basis.append(ux_j)
            uy_basis.append(uy_j)
            ub_j = self._interp_field(ux_j, xb, yb)
            vb_j = self._interp_field(uy_j, xb, yb)
            A[:, j] = ub_j * nx_b + vb_j * ny_b

        rhs = -(ux_inf * nx_b + uy_inf * ny_b)

        te_offsets = [te_offset_index, te_offset_index + 4, te_offset_index + 8]
        K = np.zeros((len(te_offsets), n_total), dtype=float)
        d = np.zeros(len(te_offsets), dtype=float)
        for row, off in enumerate(te_offsets):
            y_up, y_lo, t_up, t_lo = self._tail_points(geom, offset_index=off)
            upx = np.array([y_up[0]])
            upy = np.array([y_up[1]])
            lox = np.array([y_lo[0]])
            loy = np.array([y_lo[1]])
            for j in range(n_total):
                uj_up = self._interp_field(ux_basis[j], upx, upy)[0]
                vj_up = self._interp_field(uy_basis[j], upx, upy)[0]
                uj_lo = self._interp_field(ux_basis[j], lox, loy)[0]
                vj_lo = self._interp_field(uy_basis[j], lox, loy)[0]
                K[row, j] = (
                    uj_up * t_up[0]
                    + vj_up * t_up[1]
                    - uj_lo * t_lo[0]
                    - vj_lo * t_lo[1]
                )
            d[row] = -(
                ux_inf * t_up[0]
                + uy_inf * t_up[1]
                - ux_inf * t_lo[0]
                - uy_inf * t_lo[1]
            )

        A_w = boundary_weights[:, None] * A
        rhs_w = boundary_weights * rhs

        col_scale = np.sqrt(np.mean(A_w**2, axis=0) + np.mean(K**2, axis=0) + 1e-14)
        A_s = A_w / col_scale[None, :]
        K_s = K / col_scale[None, :]

        H = A_s.T @ A_s + kutta_weight * (K_s.T @ K_s)
        reg_diag = lam * np.full(n_total, max(div_penalty, 1e-8) ** 2)
        for j, basis_j in enumerate(basis):
            if basis_j["kind"] != "vort":
                continue
            if basis_j["family"] == "circ":
                reg_diag[j] = lam * max(vort_penalty, 1e-8) ** 2
            else:
                reg_diag[j] = lam * max(tail_vort_penalty, 1e-8) ** 2
        H += np.diag(reg_diag)

        if smooth_weight > 0.0 and n_basis > 4:
            n_side = n_basis - 1
            rows: list[np.ndarray] = []
            for i in range(max(n_side - 2, 0)):
                row = np.zeros(n_total, dtype=float)
                row[i] = 1.0
                row[i + 1] = -2.0
                row[i + 2] = 1.0
                rows.append(row)
                base = n_side
                row = np.zeros(n_total, dtype=float)
                row[base + i] = 1.0
                row[base + i + 1] = -2.0
                row[base + i + 2] = 1.0
                rows.append(row)
            tail_indices = [j for j, basis_j in enumerate(basis) if basis_j["kind"] == "vort" and basis_j["family"] == "tail"]
            for i in range(max(len(tail_indices) - 2, 0)):
                row = np.zeros(n_total, dtype=float)
                row[tail_indices[i]] = 1.0
                row[tail_indices[i + 1]] = -2.0
                row[tail_indices[i + 2]] = 1.0
                rows.append(row)
            if rows:
                L = np.vstack(rows)
                H += smooth_weight * (L.T @ L)

        g = A_s.T @ rhs_w + kutta_weight * (K_s.T @ d)
        try:
            coeffs_scaled = solve(H, g, assume_a='sym')
        except np.linalg.LinAlgError:
            coeffs_scaled = np.linalg.lstsq(H, g, rcond=1e-12)[0]
        coeffs = coeffs_scaled / col_scale

        xi = np.zeros_like(self.solver.X)
        divergence_source = np.zeros_like(self.solver.X)
        stream_scattered = np.zeros_like(self.solver.X)
        ux_scattered = np.zeros_like(self.solver.X)
        uy_scattered = np.zeros_like(self.solver.X)
        ux_div = np.zeros_like(self.solver.X)
        uy_div = np.zeros_like(self.solver.X)
        ux_vort = np.zeros_like(self.solver.X)
        uy_vort = np.zeros_like(self.solver.X)

        for cj, basis_j, psi_j, ux_j, uy_j in zip(coeffs, basis, stream_basis, ux_basis, uy_basis):
            if basis_j["kind"] == "vort":
                xi += cj * basis_j["phi"]
                ux_vort += cj * ux_j
                uy_vort += cj * uy_j
            else:
                divergence_source += cj * basis_j["phi"]
                ux_div += cj * ux_j
                uy_div += cj * uy_j
            stream_scattered += cj * psi_j
            ux_scattered += cj * ux_j
            uy_scattered += cj * uy_j

        # Only the vorticity family carries an explicit streamfunction in hhd2.
        # The velocity field in ux/uy is the actual quantity enforced and plotted.
        stream_total = psi_inf + stream_scattered
        ux_total = ux_inf + ux_scattered
        uy_total = uy_inf + uy_scattered

        ub_bdry = self._interp_field(ux_total, xb, yb)
        vb_bdry = self._interp_field(uy_total, xb, yb)
        normal_velocity_bdry = ub_bdry * nx_b + vb_bdry * ny_b
        boundary_normal_residual_l2 = float(np.linalg.norm(normal_velocity_bdry) / np.sqrt(normal_velocity_bdry.size))
        boundary_normal_residual_max = float(np.max(np.abs(normal_velocity_bdry)))

        kutta_rows_residual = K @ coeffs - d
        y_up_chk, y_lo_chk, t_up_chk, t_lo_chk = self._tail_points(geom, offset_index=te_offset_index)
        upx_chk = np.array([y_up_chk[0]])
        upy_chk = np.array([y_up_chk[1]])
        lox_chk = np.array([y_lo_chk[0]])
        loy_chk = np.array([y_lo_chk[1]])
        uu = self._interp_field(ux_total, upx_chk, upy_chk)[0]
        vu = self._interp_field(uy_total, upx_chk, upy_chk)[0]
        ul = self._interp_field(ux_total, lox_chk, loy_chk)[0]
        vl = self._interp_field(uy_total, lox_chk, loy_chk)[0]
        kutta_residual_abs = float(
            abs(
                uu * t_up_chk[0]
                + vu * t_up_chk[1]
                - ul * t_lo_chk[0]
                - vl * t_lo_chk[1]
            )
        )

        dx = self.solver.length / self.solver.X.shape[0]
        circulation = float(np.sum(xi) * dx * dx)

        self.last_diagnostics = {
            "boundary_normal_total_l2": boundary_normal_residual_l2,
            "boundary_normal_total_max": boundary_normal_residual_max,
            "boundary_normal_div_l2": float(np.linalg.norm((self._interp_field(ux_div, xb, yb) * nx_b + self._interp_field(uy_div, xb, yb) * ny_b)) / np.sqrt(normal_velocity_bdry.size)),
            "boundary_normal_vort_l2": float(np.linalg.norm((self._interp_field(ux_vort, xb, yb) * nx_b + self._interp_field(uy_vort, xb, yb) * ny_b)) / np.sqrt(normal_velocity_bdry.size)),
            "coeff_l2": float(np.linalg.norm(coeffs)),
            "coeff_linf": float(np.max(np.abs(coeffs))),
            "div_coeff_l2": float(np.linalg.norm(coeffs[:-1])),
            "vort_coeff_l2": float(abs(coeffs[-1])),
            "kutta_rows_l2": float(np.linalg.norm(kutta_rows_residual) / np.sqrt(kutta_rows_residual.size)),
            "kutta_rows_max": float(np.max(np.abs(kutta_rows_residual))),
        }

        return NACAInverseResult(
            coeffs=coeffs,
            boundary_constant=0.0,
            xi=xi,
            divergence_source=divergence_source,
            stream=stream_total,
            ux=ux_total,
            uy=uy_total,
            boundary_residual_l2=boundary_normal_residual_l2,
            boundary_normal_residual_l2=boundary_normal_residual_l2,
            boundary_normal_residual_max=boundary_normal_residual_max,
            kutta_residual_abs=kutta_residual_abs,
            circulation=circulation,
        )

    def plot_result(
        self,
        result: NACAInverseResult,
        figsize: tuple[float, float] = (7.2, 3.8),
        density: float = 5.5,
        arrowsize: float = 0.8,
        linewidth: float = 0.8,
        cmap: str = 'brg',
        speed_norm: Normalize | None = None,
    ) -> tuple[plt.Figure, plt.Axes]:
        geom = self.geometry()
        fig, ax = plt.subplots(figsize=figsize)
        speed = np.sqrt(result.ux**2 + result.uy**2)

        inside_mask = self._inside_airfoil_mask(geom)
        ux_plot = np.ma.array(result.ux.T, mask=inside_mask.T)
        uy_plot = np.ma.array(result.uy.T, mask=inside_mask.T)
        speed_plot = np.ma.array(speed.T, mask=inside_mask.T)

        strmpl = ax.streamplot(
            self.solver.X.T,
            self.solver.Y.T,
            ux_plot,
            uy_plot,
            color=speed_plot,
            cmap=cmap,
            density=density,
            arrowsize=arrowsize,
            linewidth=linewidth,
            norm=speed_norm,
            zorder=1,
        )
        fig.colorbar(strmpl.lines, ax=ax)
        ax.fill(
            np.asarray(geom["xb"]),
            np.asarray(geom["yb"]),
            facecolor='0.5',
            edgecolor='k',
            linewidth=1.5,
            zorder=10,
        )

        xpad = 0.18 * self.chord
        ypad = 0.32 * self.chord
        xb = np.asarray(geom["xb"])
        yb = np.asarray(geom["yb"])
        ax.set_xlim(np.min(xb) - xpad, np.max(xb) + xpad)
        ax.set_ylim(np.min(yb) - ypad, np.max(yb) + ypad)
        ax.set_aspect('equal')
        fig.tight_layout()
        return fig, ax


if __name__ == '__main__':
    solver = HHD2(10, 512)
    designer = NACAInverseDesigner(
        solver=solver,
        m=0.02,
        p=0.4,
        t=0.12,
        chord=6.0,
        xshift=-3.0,
        yshift=0.0,
        tilt_deg=-4.0,
    )
    result = designer.solve(
        Uinf=5,
        alpha_deg=0.0,
        n_basis=42,
        n_boundary=720,
        lam=1e-6,
        x_margin=0.04,
        tang_scale=0.75,
        norm_scale=0.08,
        te_offset_index=10,
        kutta_weight=120.0,
        div_penalty=1.0,
        vort_penalty=0.2,
        smooth_weight=0.0,
        n_tail_modes=3,
        tail_start=0.72,
        edge_weight_floor=0.8,
        edge_weight_power=0.8,
        tail_vort_penalty=0.2,
    )
    print(f'boundary residual L2        = {result.boundary_residual_l2:.6e}')
    print(f'boundary normal residual L2 = {result.boundary_normal_residual_l2:.6e}')
    print(f'boundary normal residual max= {result.boundary_normal_residual_max:.6e}')
    print(f'Kutta residual              = {result.kutta_residual_abs:.6e}')
    print(f'circulation                 = {result.circulation:.6e}')
    print(f'divergence source L1        = {np.sum(np.abs(result.divergence_source)) * (solver.length / solver.X.shape[0])**2:.6e}')
    print(f'diag normal div L2          = {designer.last_diagnostics["boundary_normal_div_l2"]:.6e}')
    print(f'diag normal vort L2         = {designer.last_diagnostics["boundary_normal_vort_l2"]:.6e}')
    print(f'diag coeff L2               = {designer.last_diagnostics["coeff_l2"]:.6e}')
    print(f'diag coeff Linf             = {designer.last_diagnostics["coeff_linf"]:.6e}')
    print(f'diag div coeff L2           = {designer.last_diagnostics["div_coeff_l2"]:.6e}')
    print(f'diag vort coeff L2          = {designer.last_diagnostics["vort_coeff_l2"]:.6e}')
    print(f'diag kutta rows L2          = {designer.last_diagnostics["kutta_rows_l2"]:.6e}')
    print(f'diag kutta rows max         = {designer.last_diagnostics["kutta_rows_max"]:.6e}')
    fig, ax = designer.plot_result(
        result,
        figsize=(6, 3),
        density=6.5,
        arrowsize=1.0,
        linewidth=0.9,
    )
    output_dir = ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'naca_inverse_streamplot.pdf'
    fig.savefig(output_path, transparent=True, bbox_inches='tight')
    plt.close(fig)
    print(f'saved figure                 = {output_path}')
