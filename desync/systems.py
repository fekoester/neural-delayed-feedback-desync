r"""Oscillator populations driven by a mean-field control input.

Conventions
-----------
All parameters may be scalars or per-batch tensors (broadcast to (B, 1)), so a
single batch can hold an ensemble of different systems (robustness sweeps,
domain randomization).

The control enters through a complex "forcing field" H_u:
  * real controller output u  ->  H_u = u * exp(i beta)   (default beta = 0)
  * complex output S (e.g. PHT Z^2 conj Z(t-tau)) -> H_u = S.

Phase oscillators (Kuramoto):
    dphi_j/dt = w_j + Im[(K z + H_u) e^{-i phi_j}] + sqrt(2D) xi_j
              = w_j + (K/N) sum_k sin(phi_k - phi_j) + u sin(beta - phi_j) + ...
so for beta = 0 a real u acts with phase response g(phi) = -sin(phi), which is
exactly the phase reduction of adding u to dx/dt of a unit-circle oscillator
x = cos phi (Stuart-Landau convention below). Observed signal X = Re z.

Ott-Antonsen (Lorentzian, centre w0, half-width Delta):
    dz/dt = (i w0 - Delta) z + (H - conj(H) z^2)/2,   H = K z + H_u.
Linearisation at z = 0: dz/dt = (K/2 - Delta + i w0) z + H_u/2, K_c = 2 Delta.
"""
from __future__ import annotations

import math

import torch

TWO_PI = 2 * math.pi


def _col(v, B, dtype, device):
    v = torch.as_tensor(v, dtype=dtype, device=device)
    if v.dim() == 0 or v.numel() == 1:
        return v.reshape(1, 1).expand(B, 1)
    return v.reshape(B, 1)


def _forcing(u, beta):
    """Complex forcing field H_u (B,) from controller output."""
    if u is None:
        return None
    if torch.is_complex(u):
        return u
    return torch.complex(u * torch.cos(beta[:, 0]), u * torch.sin(beta[:, 0]))


class System:
    """Interface. state tensors have leading batch dim B."""
    name = "system"
    accepts_complex = True

    def init_state(self, generator=None):
        raise NotImplementedError

    def drift(self, x, u):
        raise NotImplementedError

    def noise_scale(self, dt):
        """Std of additive noise increment per step (broadcastable to state),
        or None for deterministic dynamics."""
        return None

    def postprocess(self, x):
        return x

    def observe(self, x):
        """Measured scalar signal X (B,) (real mean field)."""
        raise NotImplementedError

    def mean_field(self, x):
        """Complex mean field Z (B,) -- privileged, for diagnostics / PHT."""
        raise NotImplementedError

    def order_parameter(self, x):
        return self.mean_field(x).abs()


# --------------------------------------------------------------------------
class Kuramoto(System):
    name = "kuramoto"

    def __init__(self, omega, K, D=0.0, beta=0.0):
        self.omega = omega  # (B, N)
        B, self.N = omega.shape
        self.B, self.dtype, self.device = B, omega.dtype, omega.device
        self.K = _col(K, B, self.dtype, self.device)
        self.D = _col(D, B, self.dtype, self.device)
        self.beta = _col(beta, B, self.dtype, self.device)

    def init_state(self, generator=None, spread=1.0):
        """spread=1: uniform phases; smaller spread -> partially synchronized."""
        return spread * TWO_PI * torch.rand(self.B, self.N, generator=generator,
                                            dtype=self.dtype, device=self.device)

    def drift(self, phi, u):
        c, s = torch.cos(phi), torch.sin(phi)
        Hr, Hi = self.K * c.mean(-1, keepdim=True), self.K * s.mean(-1, keepdim=True)
        Hu = _forcing(u, self.beta)
        if Hu is not None:
            Hr = Hr + Hu.real.unsqueeze(-1)
            Hi = Hi + Hu.imag.unsqueeze(-1)
        # Im(H e^{-i phi}) = Hi cos(phi) - Hr sin(phi)
        return self.omega + Hi * c - Hr * s

    def noise_scale(self, dt):
        if (self.D == 0).all():
            return None
        return torch.sqrt(2 * self.D * dt)

    def postprocess(self, phi):
        return torch.remainder(phi, TWO_PI)  # keeps float32 phases accurate

    def mean_field(self, phi):
        return torch.complex(torch.cos(phi).mean(-1), torch.sin(phi).mean(-1))

    def observe(self, phi):
        return torch.cos(phi).mean(-1)


# --------------------------------------------------------------------------
class OttAntonsen(System):
    """Thermodynamic limit of Kuramoto with Lorentzian frequencies.
    With phase noise D, uses the first-order circular-cumulant closure
    Delta -> Delta + D (exact for D = 0)."""
    name = "ott_antonsen"

    def __init__(self, B, w0, Delta, K, D=0.0, beta=0.0, dtype=torch.float64,
                 device="cpu"):
        self.B, self.dtype, self.device = B, dtype, torch.device(device)
        c = lambda v: _col(v, B, dtype, device)[:, 0]
        self.w0, self.K, self.beta = c(w0), c(K), _col(beta, B, dtype, device)
        self.Delta = c(Delta) + c(D)

    def init_state(self, generator=None, r0=None):
        """r0=None -> start on the synchronized fixed point
        R* = sqrt(1 - 2 Delta/K) (if K > K_c), random phase."""
        psi = TWO_PI * torch.rand(self.B, generator=generator, dtype=self.dtype,
                                  device=self.device)
        if r0 is None:
            r = torch.sqrt(torch.clamp(1 - 2 * self.Delta / self.K, min=1e-3))
        else:
            r = torch.as_tensor(r0, dtype=self.dtype, device=self.device).expand(self.B)
        return torch.polar(r, psi)

    def drift(self, z, u):
        H = self.K * z
        Hu = _forcing(u, self.beta)
        if Hu is not None:
            H = H + Hu
        lin = torch.complex(-self.Delta, self.w0)
        return lin * z + 0.5 * (H - H.conj() * z * z)

    def mean_field(self, z):
        return z

    def observe(self, z):
        return z.real


class OANoise(OttAntonsen):
    """OA mean field + additive finite-N noise (linear-noise surrogate of the
    N-oscillator Kuramoto network with Lorentzian frequencies):
        dz = [OA drift] dt + d eta,   <eta eta*> = (2 Delta / N) dt.
    For random frequencies its stationary second-order statistics equal the
    network's (docs/steady_state.md, scripts/noise_check.py)."""
    name = "oa_noise"

    def __init__(self, B, w0, Delta, K, N, beta=0.0, dtype=torch.float64, device="cpu"):
        super().__init__(B, w0, Delta, K, 0.0, beta, dtype=dtype, device=device)
        self.Nosc = N

    def noise_scale(self, dt):
        return torch.sqrt(self.Delta * dt / self.Nosc)  # per real component


# --------------------------------------------------------------------------
class StuartLandau(System):
    r"""dA_j/dt = (mu + i w_j - (1 + i alpha)|A_j|^2) A_j + K (Z - A_j) + H_u
       (diffusive=False: K Z instead of K (Z - A_j), as in PHT 2005 Eq. 1)
                  + sqrt(2D)(xi + i eta),         Z = <A>.
    A real u adds to dx_j/dt (x = Re A). For |A| = 1 the phase reduction is
    the Kuramoto model above with identical forcing convention."""
    name = "stuart_landau"

    def __init__(self, omega, K, mu=1.0, alpha=0.0, D=0.0, beta=0.0, diffusive=True):
        self.diffusive = diffusive  # False: coupling K*Z (PHT 2005 Eq. 1)
        self.omega = omega
        B, self.N = omega.shape
        self.B, self.dtype, self.device = B, omega.dtype, omega.device
        c = lambda v: _col(v, B, self.dtype, self.device)
        self.K, self.mu, self.alpha, self.D, self.beta = c(K), c(mu), c(alpha), c(D), c(beta)

    def init_state(self, generator=None):
        phi = TWO_PI * torch.rand(self.B, self.N, generator=generator,
                                  dtype=self.dtype, device=self.device)
        return torch.polar(torch.sqrt(self.mu).expand(self.B, self.N).clone(), phi)

    def drift(self, A, u):
        Z = A.mean(-1, keepdim=True)
        a2 = (A * A.conj()).real
        lin = torch.complex(self.mu - a2, self.omega - self.alpha * a2)
        dA = lin * A + self.K * ((Z - A) if self.diffusive else Z)
        Hu = _forcing(u, self.beta)
        if Hu is not None:
            dA = dA + Hu.unsqueeze(-1)
        return dA

    def noise_scale(self, dt):
        if (self.D == 0).all():
            return None
        return torch.sqrt(2 * self.D * dt)

    def mean_field(self, A):
        return A.mean(-1)

    def observe(self, A):
        return A.real.mean(-1)

    def order_parameter(self, A):
        """Kuramoto (phase) order parameter |<A/|A|>|."""
        return (A / A.abs().clamp_min(1e-12)).mean(-1).abs()


# --------------------------------------------------------------------------
class BonhoefferVanDerPol(System):
    r"""Ensemble of Bonhoeffer-van der Pol (FitzHugh-Nagumo) units with
    mean-field coupling (Rosenblum-Pikovsky 2004 / Krylov et al. 2020 type):
        dx_i/dt = x_i - x_i^3/3 - y_i + I_i + eps X + u + sqrt(2D) xi_i
        dy_i/dt = c (x_i + a - b y_i),          X = <x>.
    Defaults are from Krylov et al. 2020 (see presets.py)."""
    name = "bvdp"
    accepts_complex = False

    def __init__(self, I, eps, a=0.7, b=0.8, c=0.1, D=0.0, center=(0.0, 0.0)):
        self.I = I  # (B, N)
        B, self.N = I.shape
        self.B, self.dtype, self.device = B, I.dtype, I.device
        col = lambda v: _col(v, B, self.dtype, self.device)
        self.eps, self.a, self.b, self.c, self.D = col(eps), col(a), col(b), col(c), col(D)
        self.center = center

    def init_state(self, generator=None):
        # Krylov et al. code: x, y uniform in [-1, 1]
        x = 2 * torch.rand(self.B, self.N, generator=generator, dtype=self.dtype,
                           device=self.device) - 1
        y = 2 * torch.rand(self.B, self.N, generator=generator, dtype=self.dtype,
                           device=self.device) - 1
        return torch.stack([x, y], -1)

    def drift(self, s, u):
        if u is not None and torch.is_complex(u):
            raise TypeError("BvdP ensemble takes a real control signal")
        x, y = s[..., 0], s[..., 1]
        X = x.mean(-1, keepdim=True)
        dx = x - x ** 3 / 3 - y + self.I + self.eps * X
        if u is not None:
            dx = dx + u.unsqueeze(-1)
        dy = self.c * (x + self.a - self.b * y)
        return torch.stack([dx, dy], -1)

    def noise_scale(self, dt):
        if (self.D == 0).all():
            return None
        z = torch.zeros_like(self.D)
        return torch.stack([torch.sqrt(2 * self.D * dt), z], -1)  # (B,1,2)

    def observe(self, s):
        return s[..., 0].mean(-1)

    def mean_field(self, s):
        """Geometric complex mean field <x> + i<y> (NOT an analytic signal)."""
        return torch.complex(s[..., 0].mean(-1), s[..., 1].mean(-1))

    def order_parameter(self, s):
        """Approximate phase order parameter from geometric phases around
        `center` (diagnostic only)."""
        th = torch.atan2(s[..., 1] - self.center[1], s[..., 0] - self.center[0])
        return torch.complex(torch.cos(th).mean(-1), torch.sin(th).mean(-1)).abs()


# --------------------------------------------------------------------------
class HindmarshRose(System):
    r"""Ensemble of Hindmarsh-Rose neurons, mean-field coupled:
        dx/dt = y + 3x^2 - x^3 - z + I_i + eps X + u + sqrt(2D) xi
        dy/dt = 1 - 5x^2 - y
        dz/dt = r (s (x - x_R) - z),             X = <x>."""
    name = "hindmarsh_rose"
    accepts_complex = False

    def __init__(self, I, eps, r=0.006, s=4.0, xR=-1.6, D=0.0, center=(0.0, -5.0)):
        self.I = I
        B, self.N = I.shape
        self.B, self.dtype, self.device = B, I.dtype, I.device
        col = lambda v: _col(v, B, self.dtype, self.device)
        self.eps, self.r, self.s, self.xR, self.D = col(eps), col(r), col(s), col(xR), col(D)
        self.center = center

    def init_state(self, generator=None):
        g = dict(generator=generator, dtype=self.dtype, device=self.device)
        x = 3 * torch.rand(self.B, self.N, **g) - 1.5
        y = -10 * torch.rand(self.B, self.N, **g)
        z = 2.5 + 1.0 * torch.rand(self.B, self.N, **g)
        return torch.stack([x, y, z], -1)

    def drift(self, st, u):
        if u is not None and torch.is_complex(u):
            raise TypeError("Hindmarsh-Rose ensemble takes a real control signal")
        x, y, z = st[..., 0], st[..., 1], st[..., 2]
        X = x.mean(-1, keepdim=True)
        dx = y + 3 * x ** 2 - x ** 3 - z + self.I + self.eps * X
        if u is not None:
            dx = dx + u.unsqueeze(-1)
        dy = 1 - 5 * x ** 2 - y
        dz = self.r * (self.s * (x - self.xR) - z)
        return torch.stack([dx, dy, dz], -1)

    def noise_scale(self, dt):
        if (self.D == 0).all():
            return None
        z = torch.zeros_like(self.D)
        return torch.stack([torch.sqrt(2 * self.D * dt), z, z], -1)

    def observe(self, st):
        return st[..., 0].mean(-1)

    def mean_field(self, st):
        return torch.complex(st[..., 0].mean(-1), st[..., 1].mean(-1))

    def order_parameter(self, st):
        th = torch.atan2(st[..., 1] - self.center[1], st[..., 0] - self.center[0])
        return torch.complex(torch.cos(th).mean(-1), torch.sin(th).mean(-1)).abs()
