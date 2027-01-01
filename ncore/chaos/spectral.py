"""Doubly periodic pseudo-spectral helpers in JAX: the grid, derivatives, the Jacobian, the zonal mean / eddy split
of the plane and a low-storage IMEX Runge-Kutta step.

Layout of every field: ``[..., nx, ny]``, x = the zonal direction (the one that is averaged), y = the meridional one.
Spectral fields are ``rfft2`` of that, ``[..., nx, ny // 2 + 1]``. This is the layout of HydroGym's JAX solvers
(``hydrogym.jax.envs.kolmogorov``), so a HydroGym state can be read without a transpose.

Sign convention (meteorological, Frisius & Fraedrich): u = -dpsi/dy, v = dpsi/dx, zeta = lap(psi), J(a, b) = a_x b_y - a_y b_x.
"""
from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np

# Carpenter & Kennedy's five-stage low-storage Runge-Kutta scheme with a Crank-Nicolson linear part, the scheme of
# jax-cfd (Kochkov et al. 2021) that HydroGym's ``RungeKuttaCrankNicolson`` uses as well.
_ALPHA = (0.0, 0.1496590219993, 0.3704009573644, 0.6222557631345, 0.9582821306748, 1.0)
_BETA = (0.0, -0.4178904745, -1.192151694643, -1.697784692471, -1.514183444257)
_GAMMA = (0.1496590219993, 0.3792103129999, 0.8229550293869, 0.6994504559488, 0.1530572479681)


def imex_step(u, explicit, linear, dt):
    """One step of du/dt = explicit(u) + linear * u, ``linear`` a diagonal operator in spectral space."""
    h = 0.0
    for k in range(5):
        h = explicit(u) + _BETA[k] * h
        mu = 0.5 * dt * (_ALPHA[k + 1] - _ALPHA[k])
        u = (u + _GAMMA[k] * dt * h + mu * linear * u) / (1.0 - mu * linear)
    return u


@dataclasses.dataclass(frozen=True)
class Grid:
    """A doubly periodic grid of ``nx`` x ``ny`` points on ``[0, lx) x [0, ly)``."""

    nx: int = 64
    ny: int = 64
    lx: float = 2 * np.pi
    ly: float = 2 * np.pi

    def __post_init__(self):
        kx = 2 * np.pi * np.fft.fftfreq(self.nx, self.lx / self.nx)
        ky = 2 * np.pi * np.fft.rfftfreq(self.ny, self.ly / self.ny)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        k2 = KX**2 + KY**2
        mask = (np.abs(KX) <= (2 / 3) * np.abs(kx).max()) & (np.abs(KY) <= (2 / 3) * np.abs(ky).max())
        x = np.arange(self.nx) * self.lx / self.nx
        y = np.arange(self.ny) * self.ly / self.ny
        X, Y = np.meshgrid(x, y, indexing="ij")
        f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
        for name, val in dict(KX=f32(KX), KY=f32(KY), K2=f32(k2), K2inv=f32(np.where(k2 > 0, 1 / np.maximum(k2, 1e-30), 0.0)),
                              mask=f32(mask), X=f32(X), Y=f32(Y), x=f32(x), y=f32(y), m=np.abs(np.round(kx * self.lx / (2 * np.pi))).astype(np.int32)).items():
            object.__setattr__(self, name, val)

    # ---- transforms and derivatives (spectral in, spectral out unless said otherwise)
    def fft(self, a):
        return jnp.fft.rfft2(a, axes=(-2, -1))

    def ifft(self, a_hat):
        return jnp.fft.irfft2(a_hat, s=(self.nx, self.ny), axes=(-2, -1))

    def dx(self, a_hat):
        return 1j * self.KX * a_hat

    def dy(self, a_hat):
        return 1j * self.KY * a_hat

    def lap(self, a_hat):
        return -self.K2 * a_hat

    def inv_lap(self, a_hat):
        return -self.K2inv * a_hat

    def dealias(self, a_hat):
        return a_hat * self.mask

    def jacobian(self, psi_hat, q_hat):
        """J(psi, q) = d(uq)/dx + d(vq)/dy with u = -psi_y, v = psi_x, 2/3-dealiased; spectral."""
        u, v, q = self.ifft(-self.dy(psi_hat)), self.ifft(self.dx(psi_hat)), self.ifft(q_hat)
        return self.dealias(self.dx(self.fft(u * q)) + self.dy(self.fft(v * q)))

    # ---- the two parts of a field in physical space: W = M + A, the main stream and the eddies
    @staticmethod
    def zonal(a):
        return a.mean(-2, keepdims=True)

    @staticmethod
    def eddy(a):
        return a - a.mean(-2, keepdims=True)

    @staticmethod
    def mean(a):
        """Domain mean over x and y."""
        return a.mean((-2, -1))

    def ddy(self, a):
        """d/dy of a physical field (spectral derivative along y only; works on zonal means ``[..., 1, ny]``)."""
        ky = 2 * np.pi * np.fft.rfftfreq(self.ny, self.ly / self.ny).astype(np.float32)
        return jnp.fft.irfft(1j * ky * jnp.fft.rfft(a, axis=-1), n=self.ny, axis=-1)

    def xfft(self, a):
        """Fourier coefficients along x only, ``[..., nx, ny]`` (complex), normalised so that the zonal covariance of
        two fields is ``sum_m Re(a_m conj(b_m))`` over all m != 0."""
        return jnp.fft.fft(a, axis=-2) / self.nx
