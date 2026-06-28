"""MuJoCo model + closed-loop rollout harness for the torque-limited inverted pendulum.

The model is generated from config.CFG, so it is byte-for-byte consistent with the
analytical ODE and the offline solver:

  * mass m, length L, gravity g, torque limit tau_max come straight from CFG;
  * the <inertial> element places the COM at Lc = L/2 with inertia (1/12) m L^2 about the
    COM, so the parallel-axis inertia about the hinge is (1/3) m L^2 = CFG.I (verified
    directly in step0_consistency.py via mj_fullM);
  * no damping / armature / friction, RK4 integrator -> reproduces the pure EOM.

Sign convention: at theta = 0 the rod points straight up (+z); the hinge axis is +y, so a
positive theta tilts the rod toward +x and gravity produces +m g Lc sin(theta) about the
axis -- exactly the destabilising term in the analytical EOM.

Two rollout "modes" are provided through control-law builders:
  * make_feedforward(ref)  -> open-loop replay of the offline tau*(t)  (Step B)
  * make_pd(cfg, ref)      -> PD tracking of the offline reference     (Step C)
  * make_lqr(cfg)          -> LQR regulation about upright             (Step C, optional)
"""
from __future__ import annotations

import numpy as np
import mujoco
from scipy.linalg import solve_continuous_are

from config import CFG, Config


# ----------------------------------------------------------------------------- model
def _model_xml(cfg: Config) -> str:
    I_com = cfg.I_com                       # (1/12) m L^2 about COM (the bending axes)
    Izz = max(1e-8, 1e-6 * cfg.m * cfg.L ** 2)   # thin-rod axial inertia ~0, kept positive
    return f"""
<mujoco model="inverted_pendulum">
  <option timestep="{cfg.dt}" integrator="RK4" gravity="0 0 -{cfg.g}"/>
  <worldbody>
    <body name="pole" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" pos="0 0 0"
             damping="0" armature="0" frictionloss="0" limited="false"/>
      <inertial pos="0 0 {cfg.Lc}" mass="{cfg.m}" diaginertia="{I_com} {I_com} {Izz}"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 {cfg.L}" size="0.02"
            contype="0" conaffinity="0" rgba="0.2 0.45 0.85 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="ankle" joint="hinge" gear="1"
           ctrlrange="-{cfg.tau_max} {cfg.tau_max}" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


def build_model(cfg: Config = CFG):
    """Return (model, data) for the inverted pendulum described by cfg."""
    model = mujoco.MjModel.from_xml_string(_model_xml(cfg))
    data = mujoco.MjData(model)
    return model, data


# ------------------------------------------------------------------------ control laws
def make_zero():
    """Passive (zero-torque) control -- used for the Step-0 consistency check."""
    return lambda t, theta, thetadot: 0.0


def make_feedforward(ref: dict):
    """Open-loop replay of the offline optimal torque tau*(t).

    No state feedback whatsoever -- this is the deliberate-failure controller of Step B.
    Beyond the planned horizon there is no plan, so the feedforward is 0.
    """
    tg, ug = np.asarray(ref["t"]), np.asarray(ref["tau"])

    def ctrl(t, theta, thetadot):
        if t >= tg[-1]:
            return 0.0
        return float(np.interp(t, tg, ug))

    return ctrl


def make_pd(ref: dict, cfg: Config = CFG):
    """PD tracking of the offline reference:  tau = tau*(t) + Kp*(theta*-theta) +
    Kd*(thetadot*-thetadot). Beyond the horizon the reference is held at upright so the
    controller keeps regulating (lets us show it HOLDS, not just reaches)."""
    tg = np.asarray(ref["t"])
    thg, thdg, ug = np.asarray(ref["theta"]), np.asarray(ref["thetadot"]), np.asarray(ref["tau"])

    def ctrl(t, theta, thetadot):
        if t <= tg[-1]:
            tau_ff = float(np.interp(t, tg, ug))
            th_ref = float(np.interp(t, tg, thg))
            thd_ref = float(np.interp(t, tg, thdg))
        else:
            tau_ff, th_ref, thd_ref = 0.0, 0.0, 0.0   # hold upright after the horizon
        return tau_ff + cfg.Kp * (th_ref - theta) + cfg.Kd * (thd_ref - thetadot)

    return ctrl


def compute_lqr(cfg: Config = CFG) -> np.ndarray:
    """LQR gain about the upright equilibrium.

    Linearisation:  A = [[0, 1], [m g Lc / I, 0]],  B = [[0], [1/I]].
    Returns K (length-2) such that  u = -K @ [theta, thetadot].
    """
    A = np.array([[0.0, 1.0], [cfg.m * cfg.g * cfg.Lc / cfg.I, 0.0]])
    B = np.array([[0.0], [1.0 / cfg.I]])
    Q = np.diag(cfg.lqr_Q)
    R = np.array([[cfg.lqr_R]])
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K.flatten()


def make_lqr(cfg: Config = CFG):
    """LQR regulation about upright (ignores the reference trajectory)."""
    K = compute_lqr(cfg)

    def ctrl(t, theta, thetadot):
        return float(-(K[0] * theta + K[1] * thetadot))

    return ctrl


# ---------------------------------------------------------------------------- rollout
def rollout(cfg: Config, y0, control_fn, T: float, *, noise_std: float | None = None,
            noise_seed: int = 0, model=None, data=None) -> dict:
    """Step MuJoCo from y0 = [theta0, thetadot0] under control_fn(t, theta, thetadot)->tau.

    Torque is saturated to +-tau_max with an explicit clip (matching analytical & CasADi);
    optional zero-mean Gaussian process noise can be added to the commanded torque.

    Returns dict: t, theta, thetadot, tau (arrays) and fell / recovered (bool).
    """
    if model is None or data is None:
        model, data = build_model(cfg)
    mujoco.mj_resetData(model, data)
    data.qpos[0] = y0[0]
    data.qvel[0] = y0[1]
    mujoco.mj_forward(model, data)

    n = int(round(T / cfg.dt))
    ts = np.zeros(n + 1)
    th = np.zeros(n + 1)
    thd = np.zeros(n + 1)
    tau_rec = np.zeros(n + 1)

    if noise_std is None:
        noise_std = cfg.process_noise_std
    rng = np.random.default_rng(noise_seed) if noise_std and noise_std > 0 else None

    fell = False
    for k in range(n + 1):
        t = k * cfg.dt
        theta = float(data.qpos[0])
        thetadot = float(data.qvel[0])
        tau = control_fn(t, theta, thetadot)
        if rng is not None:
            tau += rng.normal(0.0, noise_std)
        tau = float(np.clip(tau, -cfg.tau_max, cfg.tau_max))

        ts[k], th[k], thd[k], tau_rec[k] = t, theta, thetadot, tau
        if abs(theta) > cfg.fall_angle:
            fell = True
        if k < n:
            data.ctrl[0] = tau
            mujoco.mj_step(model, data)

    recovered = (not fell
                 and abs(th[-1]) < cfg.theta_recover_tol
                 and abs(thd[-1]) < cfg.thetadot_recover_tol)
    return {"t": ts, "theta": th, "thetadot": thd, "tau": tau_rec,
            "fell": fell, "recovered": recovered}


if __name__ == "__main__":
    cfg = CFG
    model, data = build_model(cfg)
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)   # mujoco>=3: (model, data, dst); reads qM from data
    print("MuJoCo model self-check:")
    print(f"  generalized inertia M[0,0] = {M[0, 0]:.5f}   (config I = {cfg.I:.5f})")
    K = compute_lqr(cfg)
    print(f"  LQR gain K = [{K[0]:.3f}, {K[1]:.3f}]")
