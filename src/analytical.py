"""Analytical ground-truth dynamics of the torque-limited inverted pendulum.

    EOM:  I * thetaddot = m * g * Lc * sin(theta) + tau ,   |tau| <= tau_max

theta is measured from upright (theta = 0 unstable). This module is the reference both
the MuJoCo model and the CasADi/Moco offline solver are validated against in Step 0. All
parameters come from config.CFG, so there is exactly one set of physics in the project.
"""
from __future__ import annotations

import numpy as np

from config import CFG, Config

# NOTE: scipy is imported lazily inside simulate() only. In the stage-2 conda env, OpenSim's
# bundled BLAS/LAPACK clashes with scipy's, and calling scipy.integrate.solve_ivp AFTER
# OpenSim is loaded hard-crashes the process. The numpy-only simulate_rk4() below is used on
# that path (offline_solve sanity re-integration, step0_opensim) so we never touch scipy there.


def clip_tau(tau, cfg: Config = CFG) -> float:
    """Saturate torque to +-tau_max. The SAME limit is enforced in MuJoCo (controller
    clip) and CasADi (path constraint), so saturation is identical across all three."""
    return float(np.clip(tau, -cfg.tau_max, cfg.tau_max))


def thetaddot(theta: float, tau: float, cfg: Config = CFG) -> float:
    """Angular acceleration from the shared EOM (with torque saturation applied)."""
    return (cfg.m * cfg.g * cfg.Lc * np.sin(theta) + clip_tau(tau, cfg)) / cfg.I


def _rhs(t, y, tau_func, cfg):
    theta, thetadot = y
    tau = tau_func(t, theta, thetadot)
    return [thetadot, thetaddot(theta, tau, cfg)]


def simulate(y0, tau_func, T, cfg: Config = CFG, dt: float | None = None,
             rtol: float = 1e-10, atol: float = 1e-12) -> dict:
    """Integrate the analytical ODE with a tight-tolerance adaptive RK45 (scipy).

    Use this in the stage-1 venv (scipy present, no OpenSim). Do NOT call it in the stage-2
    conda env -- use simulate_rk4() there (see module note).

    Args:
        y0:        [theta0, thetadot0]
        tau_func:  callable (t, theta, thetadot) -> tau   (control law / feedforward)
        T:         final time [s]
    Returns dict with arrays t, theta, thetadot, tau.
    """
    from scipy.integrate import solve_ivp   # lazy: see module note
    if dt is None:
        dt = cfg.dt
    t_eval = np.arange(0.0, T + 0.5 * dt, dt)
    sol = solve_ivp(_rhs, (0.0, float(t_eval[-1])), y0, t_eval=t_eval,
                    args=(tau_func, cfg), method="RK45",
                    rtol=rtol, atol=atol, max_step=dt)
    theta, thetadot = sol.y[0], sol.y[1]
    tau = np.array([clip_tau(tau_func(t, th, thd), cfg)
                    for t, th, thd in zip(sol.t, theta, thetadot)])
    return {"t": sol.t, "theta": theta, "thetadot": thetadot, "tau": tau}


def simulate_rk4(y0, tau_func, T, cfg: Config = CFG, dt: float | None = None) -> dict:
    """Fixed-step RK4 integration of the analytical ODE -- numpy only, NO scipy.

    Used wherever scipy must be avoided (stage-2 conda env). At dt=1e-3 this matches the
    adaptive RK45 to ~1e-6, which is plenty for the sanity re-integration and the OpenSim
    passive reference.
    """
    if dt is None:
        dt = cfg.dt
    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    theta = np.zeros(n + 1)
    thetadot = np.zeros(n + 1)
    tau = np.zeros(n + 1)
    y = np.array(y0, dtype=float)

    def deriv(ti, yy):
        return np.array([yy[1], thetaddot(yy[0], tau_func(ti, yy[0], yy[1]), cfg)])

    theta[0], thetadot[0] = y
    tau[0] = clip_tau(tau_func(0.0, y[0], y[1]), cfg)
    for k in range(n):
        tk = t[k]
        k1 = deriv(tk, y)
        k2 = deriv(tk + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = deriv(tk + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = deriv(tk + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        theta[k + 1], thetadot[k + 1] = y
        tau[k + 1] = clip_tau(tau_func(t[k + 1], y[0], y[1]), cfg)
    return {"t": t, "theta": theta, "thetadot": thetadot, "tau": tau}


def passive_release(theta0_small: float, T: float, cfg: Config = CFG,
                    dt: float | None = None) -> dict:
    """Zero-torque release from a small angle -- the Step-0 model-consistency stimulus."""
    return simulate([theta0_small, 0.0], lambda t, th, thd: 0.0, T, cfg, dt)


if __name__ == "__main__":
    cfg = CFG
    out = passive_release(0.05, 1.0, cfg)
    print("Analytical passive release from 0.05 rad, tau=0:")
    print(f"  theta(0)   = {out['theta'][0]:.5f} rad")
    print(f"  theta(1 s) = {out['theta'][-1]:.5f} rad   (diverges -> inverted/unstable OK)")
    # linear prediction theta(t)=theta0*cosh(omega t) for small angles, as a sanity anchor
    lin = 0.05 * np.cosh(cfg.omega_unstable * 1.0)
    print(f"  small-angle cosh prediction at 1 s = {lin:.5f} rad (nonlinear sin softens it)")
