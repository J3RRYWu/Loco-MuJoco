"""Step 0 (stage 2): certify that the OpenSim model matches the analytical ODE.

Run this in the conda env that has OpenSim. It mirrors step0_consistency.py (analytical vs
MuJoCo) but for the OpenSim model used by the real Moco backend, completing the THREE-way
consistency: analytical <-> MuJoCo <-> OpenSim, all from the same config.CFG.

Checks:
  1. instantaneous angular acceleration at a small tilt (zero torque) matches analytical
     thetaddot -- verifies inertia (parallel-axis), gravity magnitude AND sign together.
  2. full passive (zero-torque) release trajectory overlay vs analytical.
"""
from __future__ import annotations

import os

import numpy as np

import analytical          # scipy import is lazy; we only call the numpy-only RK4 here
import offline_solve
from config import CFG

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_NPZ = os.path.join(RESULTS, "step0_opensim_data.npz")
TOL_ACC = 1e-6
TOL_TRAJ = 1e-3
# NOTE: this script runs in the stage-2 OpenSim conda env, where BOTH scipy.solve_ivp AND
# matplotlib clash with OpenSim's bundled DLLs. So we do NO scipy and NO plotting here -- we
# save the trajectories to DATA_NPZ and let plot_stage2.py (run in the venv) draw the figure.


def main():
    cfg = CFG
    os.makedirs(RESULTS, exist_ok=True)
    import opensim as osim
    print("=" * 68)
    print(f"STEP 0 (stage 2)  --  analytical <-> OpenSim model consistency "
          f"(OpenSim {osim.GetVersion()})")
    print("=" * 68)

    # ---- Check 1: instantaneous acceleration at a small tilt -------------------------
    theta_test = 0.1
    model = offline_solve.build_opensim_model(cfg)
    state = model.initSystem()
    coord = model.getCoordinateSet().get("theta")
    coord.setValue(state, theta_test)
    coord.setSpeedValue(state, 0.0)
    model.realizeAcceleration(state)
    acc_os = float(coord.getAccelerationValue(state))
    acc_an = analytical.thetaddot(theta_test, 0.0, cfg)
    err_a = abs(acc_os - acc_an)
    print(f"[1] thetaddot @0.1 rad : OpenSim {acc_os:.6f}  vs  analytical {acc_an:.6f}  "
          f"|err|={err_a:.2e}  -> {'OK' if err_a < TOL_ACC else 'FAIL'}")
    print(f"    (both > 0 -> gravity destabilises: genuinely inverted, correct sign)")

    # ---- Check 2: passive release overlay -------------------------------------------
    # numpy-only RK4 for the analytical reference (scipy.solve_ivp crashes once OpenSim's
    # BLAS is loaded in this conda env -- see analytical.py module note).
    theta_small, T = 0.05, 1.0
    a = analytical.simulate_rk4([theta_small, 0.0], lambda t, th, thd: 0.0, T, cfg)
    ts, ths = offline_solve.opensim_passive(cfg, theta_small, T)
    th_os_on_a = np.interp(a["t"], ts, ths)
    dev = np.abs(a["theta"] - th_os_on_a)
    max_dev = float(np.max(dev))
    print(f"[2] passive release    : max |theta_an - theta_os| over {T}s = {max_dev:.2e} rad "
          f"-> {'OK' if max_dev < TOL_TRAJ else 'FAIL'}")
    print(f"    theta_an({T}s)={a['theta'][-1]:.4f}, theta_os({T}s)={ths[-1]:.4f} (diverges)")

    np.savez(DATA_NPZ, t_an=a["t"], theta_an=a["theta"], t_os=ts, theta_os=ths,
             max_dev=max_dev, acc_os=acc_os, acc_an=acc_an)
    print(f"\nsaved data -> {DATA_NPZ}  (plot with: python plot_stage2.py  in the venv)")

    ok = (err_a < TOL_ACC) and (max_dev < TOL_TRAJ)
    print("\nSTEP 0 (stage 2) RESULT:",
          "PASS -- OpenSim model matches; three-way consistency complete"
          if ok else "FAIL -- OpenSim model differs from the shared config")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
