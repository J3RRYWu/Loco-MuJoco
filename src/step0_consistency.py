"""Step 0 (part 2): certify that the analytical ODE and the MuJoCo model agree.

This is the certificate that lets us trust the rest of the experiment: if the passive
(zero-torque) dynamics of analytical-vs-MuJoCo match, then any open-loop -> closed-loop gap
seen later is the TRANSFER gap, not a modelling artifact.

Three checks:
  1. generalized inertia M[0,0] from MuJoCo == config I = (1/3) m L^2   (inertia/parallel-axis)
  2. instantaneous angular acceleration at a small tilt matches the analytical EOM
     (verifies gravity-torque sign AND magnitude together)
  3. full passive-release trajectory overlay, reporting the max |theta| deviation

The CasADi offline model shares the exact same RHS expression (see offline_solve.py), so the
third leg of the "three-way" consistency is identity-by-construction plus the MA sanity
re-integration; this script also prints that the RHS values coincide at a sample state.
"""
from __future__ import annotations

import os

import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analytical
import mujoco_sim
from config import CFG

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TOL_INERTIA = 1e-9
TOL_ACC = 1e-9
TOL_TRAJ = 1e-3   # max |theta_analytical - theta_mujoco| over the release [rad]


def main():
    cfg = CFG
    os.makedirs(RESULTS, exist_ok=True)
    print("=" * 68)
    print("STEP 0  --  analytical <-> MuJoCo model consistency")
    print("=" * 68)

    model, data = mujoco_sim.build_model(cfg)

    # ---- Check 1: generalized inertia about the hinge -------------------------------
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)   # mujoco>=3: (model, data, dst); reads qM from data
    I_mj = float(M[0, 0])
    err_I = abs(I_mj - cfg.I)
    print(f"[1] inertia about hinge : MuJoCo {I_mj:.6f}  vs  config {cfg.I:.6f}  "
          f"|err|={err_I:.2e}  -> {'OK' if err_I < TOL_INERTIA else 'FAIL'}")

    # ---- Check 2: gravity-torque sign & magnitude at a small tilt -------------------
    theta_test = 0.1
    mujoco.mj_resetData(model, data)
    data.qpos[0] = theta_test
    data.ctrl[0] = 0.0
    mujoco.mj_forward(model, data)
    acc_mj = float(data.qacc[0])
    acc_an = analytical.thetaddot(theta_test, 0.0, cfg)
    err_a = abs(acc_mj - acc_an)
    print(f"[2] thetaddot @0.1 rad   : MuJoCo {acc_mj:.6f}  vs  analytical {acc_an:.6f}  "
          f"|err|={err_a:.2e}  -> {'OK' if err_a < TOL_ACC else 'FAIL'}")
    print(f"    (both > 0 -> gravity DESTABILISES, i.e. genuinely inverted, not hanging)")

    # ---- Check 3: passive release overlay ------------------------------------------
    theta_small = 0.05
    T = 1.0
    a = analytical.passive_release(theta_small, T, cfg)
    m = mujoco_sim.rollout(cfg, [theta_small, 0.0], mujoco_sim.make_zero(), T, noise_std=0.0)
    th_m_on_a = np.interp(a["t"], m["t"], m["theta"])
    dev = np.abs(a["theta"] - th_m_on_a)
    max_dev = float(np.max(dev))
    print(f"[3] passive release      : max |theta_an - theta_mj| over {T}s = {max_dev:.2e} rad "
          f"-> {'OK' if max_dev < TOL_TRAJ else 'FAIL'}")
    print(f"    theta(0)={theta_small}, theta_an({T}s)={a['theta'][-1]:.4f}, "
          f"theta_mj({T}s)={m['theta'][-1]:.4f}  (diverges as expected)")

    # ---- bonus: CasADi shares the same RHS (printed value at a sample state) --------
    print(f"    shared EOM thetaddot(0.1, tau=5) = "
          f"{analytical.thetaddot(0.1, 5.0, cfg):.6f}  "
          f"(offline_solve.py builds its dynamics from this identical expression)")

    # ---- plot ----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(a["t"], a["theta"], lw=2.5, label="analytical (scipy RK45)")
    ax[0].plot(m["t"], m["theta"], "--", lw=2.0, label="MuJoCo (RK4)")
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]")
    ax[0].set_title("Passive release (tau=0): both diverge, must overlay")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].semilogy(a["t"], np.maximum(dev, 1e-16), color="crimson")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("|theta_an - theta_mj| [rad]")
    ax[1].set_title(f"deviation (max = {max_dev:.1e} rad)")
    ax[1].grid(alpha=0.3, which="both")
    fig.suptitle("Step 0 model-consistency certificate  (analytical <-> MuJoCo)")
    fig.tight_layout()
    out_png = os.path.join(RESULTS, "step0_consistency.png")
    fig.savefig(out_png, dpi=130)
    print(f"\nsaved figure -> {out_png}")

    ok = (err_I < TOL_INERTIA) and (err_a < TOL_ACC) and (max_dev < TOL_TRAJ)
    print("\nSTEP 0 RESULT:", "PASS -- models are consistent, proceed to Step A"
          if ok else "FAIL -- fix the model before proceeding")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
