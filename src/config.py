"""Single source of truth for ALL physical + experiment parameters.

The analytical ODE (analytical.py), the MuJoCo model (mujoco_sim.py) and the offline
optimal-control solver (offline_solve.py) ALL pull their numbers from here, so the three
models are guaranteed identical. This is deliberate: the ONLY gap we want to study is the
open-loop -> closed-loop transfer gap, NOT a model mismatch. Do not hard-code a physical
parameter anywhere else -- add it here and import CFG.

System: torque-limited inverted pendulum (single uniform rod hinged at the base; the
minimal "ankle-strategy" standing-balance model).

    EOM:  I * thetaddot = m * g * Lc * sin(theta) + tau ,   |tau| <= tau_max

theta is measured from upright (theta = 0 is the UNSTABLE equilibrium). For a uniform rod
hinged at one end:  I = (1/3) m L^2  about the hinge,  Lc = L/2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    # ----- Physical parameters (uniform rod, hinged at base) -----
    m: float = 10.0          # rod mass [kg]
    L: float = 1.0           # rod length [m]
    g: float = 9.81          # gravitational acceleration [m/s^2]
    tau_max: float = 30.0    # actuator torque saturation [N*m]
    #   theta_hold = asin(tau_max/(m g Lc)) is the largest tilt the actuator can statically
    #   hold; with tau_max=30 -> theta_hold ~ 0.66 rad. Kept comfortably above theta0=0.25 so
    #   the closed-loop basin is authority-limited well beyond the open-loop fall threshold
    #   (the feedback advantage is visible on BOTH signs), while saturation still bites for
    #   the offline solve and for large perturbations.

    # ----- Time / integration -----
    dt: float = 1.0e-3       # MuJoCo timestep & trajectory resampling step [s]

    # ----- Perturbation (Steps A / B / C) -----
    theta0: float = 0.25     # nominal initial tilt the offline solver plans for [rad]
    thetadot0: float = 0.0   # nominal initial angular velocity [rad/s]
    # delta sweep (both signs) applied to theta0 for the open-loop vs closed-loop test [rad].
    # Refined near 0 to resolve the (small) open-loop threshold; spans +-0.5 to cover the
    # (much wider) closed-loop basin.
    delta_list: tuple = (-0.50, -0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.17, -0.15,
                         -0.13, -0.10, -0.07, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02,
                         0.03, 0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.20, 0.25, 0.30, 0.35,
                         0.40, 0.45, 0.50)
    process_noise_std: float = 0.0   # optional torque process-noise std [N*m]; 0 disables

    # ----- Offline optimal control (Step A) -----
    oc_objective: str = "effort"   # "effort" (min integral tau^2) or "time" (min T, ~bang-bang)
    oc_horizon: float = 0.8        # planned trajectory duration T_ref [s] (~3 unstable
                                   # time-constants: long enough to be smooth, short enough
                                   # that the open-loop fall threshold is finite/resolvable)
    oc_nodes: int = 100            # number of direct-collocation nodes

    # ----- Feedback controllers (Step C) -----
    controller: str = "pd"         # "pd" (track Moco/CasADi ref) or "lqr" (regulate upright)
    Kp: float = 150.0              # PD proportional gain [N*m/rad]
    Kd: float = 30.0               # PD derivative gain [N*m/(rad/s)]
    lqr_Q: tuple = (100.0, 10.0)   # LQR state weights diag(theta, thetadot)
    lqr_R: float = 1.0             # LQR control weight

    # ----- Recovery / fall criteria -----
    hold_T: float = 1.5            # extra time simulated AFTER the horizon to test holding [s]
    theta_recover_tol: float = 0.05      # |theta| at the end to count as recovered [rad]
    thetadot_recover_tol: float = 0.20   # |thetadot| at the end to count as recovered [rad/s]
    fall_angle: float = float(np.pi / 2)  # |theta| beyond this at any time => fell [rad]

    # =================== Derived quantities (uniform rod) ===================
    @property
    def I(self) -> float:
        """Moment of inertia about the hinge: (1/3) m L^2."""
        return (1.0 / 3.0) * self.m * self.L ** 2

    @property
    def Lc(self) -> float:
        """Hinge -> centre-of-mass distance: L/2."""
        return self.L / 2.0

    @property
    def I_com(self) -> float:
        """Rod inertia about its OWN centre of mass: (1/12) m L^2.

        Used by the MuJoCo <inertial> element; parallel-axis then recovers the hinge
        inertia:  I_com + m*Lc^2 = (1/12 + 1/4) m L^2 = (1/3) m L^2 = I.
        """
        return (1.0 / 12.0) * self.m * self.L ** 2

    @property
    def theta_hold(self) -> float:
        """Largest tilt the actuator can STATICALLY hold: m g Lc sin(theta) = tau_max."""
        s = self.tau_max / (self.m * self.g * self.Lc)
        return float(np.arcsin(min(1.0, s)))

    @property
    def omega_unstable(self) -> float:
        """Growth rate of the unstable mode about upright: sqrt(m g Lc / I) = sqrt(3g/2L)."""
        return float(np.sqrt(self.m * self.g * self.Lc / self.I))


# The one instance everything imports.
CFG = Config()


if __name__ == "__main__":
    c = CFG
    print("==== Inverted-pendulum config (single source of truth) ====")
    print(f"  m={c.m} kg  L={c.L} m  g={c.g}  tau_max={c.tau_max} N*m")
    print(f"  I (about hinge) = {c.I:.4f} kg*m^2   Lc = {c.Lc} m   I_com = {c.I_com:.4f}")
    print(f"  theta0 = {c.theta0} rad ({np.degrees(c.theta0):.1f} deg)")
    print(f"  theta_hold (static limit) = {c.theta_hold:.4f} rad "
          f"({np.degrees(c.theta_hold):.1f} deg)")
    print(f"  omega_unstable = {c.omega_unstable:.3f} rad/s  "
          f"(time constant {1.0 / c.omega_unstable:.3f} s)")
    print(f"  objective = {c.oc_objective}   horizon = {c.oc_horizon} s   "
          f"nodes = {c.oc_nodes}")
