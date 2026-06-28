"""Stage-2 plotting -- RUN IN THE VENV (.venv), not the conda env.

In the OpenSim conda env, scipy.solve_ivp and matplotlib both crash against OpenSim's bundled
DLLs, so the conda-side scripts (step0_opensim.py, offline_solve.py --backend moco) only
compute and save .npz. This script reads those .npz files and draws:

  * results/step0_opensim.png        -- analytical vs OpenSim passive overlay
  * results/stepA_moco_vs_casadi.png -- real Moco vs CasADi offline solution

Run after:
  conda env:  python step0_opensim.py
  conda env:  python offline_solve.py --backend moco --no-plot
  venv:       python plot_stage2.py
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import offline_solve
from config import CFG

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STEP0_NPZ = os.path.join(RESULTS, "step0_opensim_data.npz")
MOCO_NPZ = os.path.join(RESULTS, "offline_traj_moco.npz")


def plot_step0_opensim():
    if not os.path.exists(STEP0_NPZ):
        print(f"  skip step0 overlay: {STEP0_NPZ} not found (run step0_opensim.py in conda)")
        return
    d = np.load(STEP0_NPZ)
    t_an, th_an, t_os, th_os = d["t_an"], d["theta_an"], d["t_os"], d["theta_os"]
    dev = np.abs(th_an - np.interp(t_an, t_os, th_os))
    max_dev = float(d["max_dev"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t_an, th_an, lw=2.5, label="analytical (RK4)")
    ax[0].plot(t_os, th_os, "--", lw=2, label="OpenSim (Manager)")
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]")
    ax[0].set_title("Passive release (tau=0): both diverge, must overlay")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].semilogy(t_an, np.maximum(dev, 1e-16), color="crimson")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("|theta_an - theta_os| [rad]")
    ax[1].set_title(f"deviation (max = {max_dev:.1e} rad)")
    ax[1].grid(alpha=0.3, which="both")
    fig.suptitle(f"Step 0 (stage 2): analytical <-> OpenSim  "
                 f"(accel match |err|={abs(float(d['acc_os']) - float(d['acc_an'])):.1e})")
    fig.tight_layout()
    out = os.path.join(RESULTS, "step0_opensim.png")
    fig.savefig(out, dpi=130)
    print(f"  saved {out}  (max passive deviation {max_dev:.2e} rad)")


def plot_moco_vs_casadi():
    if not os.path.exists(MOCO_NPZ) or not os.path.exists(offline_solve.TRAJ_NPZ):
        print("  skip Moco-vs-CasADi: need both offline_traj.npz (casadi) and offline_traj_moco.npz")
        return
    cas = offline_solve.load_traj(offline_solve.TRAJ_NPZ)
    moco = offline_solve.load_traj(MOCO_NPZ)
    tg = np.linspace(0.0, min(cas["T"], moco["T"]), 400)
    tau_c = np.interp(tg, cas["t"], cas["tau"]); tau_m = np.interp(tg, moco["t"], moco["tau"])
    th_c = np.interp(tg, cas["t"], cas["theta"]); th_m = np.interp(tg, moco["t"], moco["theta"])
    dtau = float(np.max(np.abs(tau_c - tau_m))); dth = float(np.max(np.abs(th_c - th_m)))
    print(f"  Moco vs CasADi: max|tau diff| = {dtau:.4f} N*m, max|theta diff| = {dth:.4e} rad")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(cas["t"], cas["theta"], lw=2.5, label="CasADi theta*")
    ax[0].plot(moco["t"], moco["theta"], "--", lw=2, label="Moco theta*")
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]")
    ax[0].set_title("angle reference"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(cas["t"], cas["tau"], lw=2.5, label="CasADi tau*")
    ax[1].plot(moco["t"], moco["tau"], "--", lw=2, label="Moco tau*")
    ax[1].axhline(CFG.tau_max, color="gray", ls=":"); ax[1].axhline(-CFG.tau_max, color="gray", ls=":")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("tau [N*m]")
    ax[1].set_title(f"optimal torque (max diff {dtau:.3f} N*m)")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.suptitle("Stage 2: real OpenSim Moco vs CasADi offline solution (same shared config)")
    fig.tight_layout()
    out = os.path.join(RESULTS, "stepA_moco_vs_casadi.png")
    fig.savefig(out, dpi=130)
    print(f"  saved {out}")


def main():
    print("Stage-2 plotting (venv):")
    plot_step0_opensim()
    plot_moco_vs_casadi()


if __name__ == "__main__":
    main()
