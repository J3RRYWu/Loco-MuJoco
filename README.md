# MVT: Offline (Moco/CasADi) → Online (MuJoCo) transfer gap for inverted-pendulum balance recovery

A minimal viable test of the hardest link in an exoskeleton perturbation-recovery pipeline:
**transferring an offline trajectory-optimization solution into a closed-loop online
simulator.** It deliberately exposes — then fixes — the fact that an open-loop optimal
torque does **not** transfer under perturbation; you need feedback.

System: a single torque-limited inverted pendulum (the minimal "ankle-strategy" standing
balance model), governed by one shared equation of motion

```
I·θ̈ = m·g·L_c·sin(θ) + τ ,   |τ| ≤ τ_max      (θ = 0 is upright/unstable)
```

with `I = (1/3) m L²` about the hinge and `L_c = L/2` (uniform rod). **All** physical
parameters live in one place (`config.py`), so the analytical ODE, the MuJoCo model, and the
offline solver are guaranteed identical — the only gap under study is open-loop → closed-loop.

## What it shows (current results)

| Quantity | Value |
|---|---|
| Offline backend | CasADi direct collocation (Hermite–Simpson) + IPOPT — **and** real OpenSim Moco (stage 2) |
| Model consistency (analytical ↔ MuJoCo, passive) | max Δθ ≈ **6e-12 rad** |
| Model consistency (analytical ↔ OpenSim, passive) | accel err **0**; passive max Δθ ≈ **6.5e-4 rad** |
| Real Moco vs CasADi offline τ* | **identical**: max\|Δτ\| = 0 N·m, max\|Δθ\| ≈ **2e-10 rad** |
| Open-loop **fall** threshold | δ ∈ **[-0.15, +0.15] rad**; beyond → topples |
| Open-loop **strict-recovery** threshold | ≈ **0** (no error correction; error grows as cosh(ωT)) |
| Closed-loop (PD) recover+hold range | **[-0.50, +0.40] rad**, ≈ **3× wider** (true basin even wider) |
| PD tracking fidelity (matched IC) | peak \|θ−θ*\| ≈ **2e-4 rad** |

See `results/summary.png` for the headline figure (angle, torque, phase portrait, recovery-vs-δ).
The three-way model consistency (analytical ↔ MuJoCo ↔ OpenSim) and the Moco-vs-CasADi
agreement mean the open-loop→closed-loop gap is genuinely the transfer gap, and it is
identical no matter which offline solver produced τ*.

## Install

Requires Python 3.11 (MuJoCo + CasADi wheels; also keeps the door open for OpenSim conda later).

```bash
# from the project root (J:\Sim_Plat4Exo)
py -3.11 -m venv .venv
.venv\Scripts\activate            # PowerShell: .venv\Scripts\Activate.ps1 ; bash: source .venv/Scripts/activate
pip install -r requirements.txt    # mujoco, casadi, numpy, scipy, matplotlib
```

## Project layout

```
Sim_Plat4Exo/
├── src/            all source code (run scripts as `python src/<name>.py` from the root)
├── results/        generated figures, reports and trajectories (written by the scripts)
├── README.md
└── requirements.txt
```

All scripts are run from the **project root** as `python src/<name>.py`; they always write to
`results/` at the root regardless of the working directory.

## Run it end to end

```bash
python src/env_check.py            # Step 0: print dependency versions
python src/step0_consistency.py    # Step 0: certify analytical == MuJoCo (passive overlay)
python src/offline_solve.py        # Step A: CasADi optimal tau*(t)  -> results/offline_traj.npz + stepA_offline.png
python src/run_experiment.py --lqr # Steps B & C: sweep delta, open-loop fails / feedback recovers
```

`run_experiment.py` produces `results/summary.png`, `results/summary.md`,
`results/stepB_openloop.png`. Use `--step b` or `--step c` to run one step in isolation.

## File map (all under `src/`)

| File | Role |
|---|---|
| `config.py` | **single source of truth** — every physical & experiment parameter |
| `analytical.py` | ground-truth ODE (scipy) + passive-release stimulus |
| `mujoco_sim.py` | MuJoCo model (built from config) + rollout harness; feedforward / PD / LQR control laws |
| `offline_solve.py` | Step A — pluggable offline solver (`casadi` now, `moco` stage 2) |
| `run_experiment.py` | Steps B & C — δ sweep, thresholds, summary figure & report |
| `step0_consistency.py` | Step 0 — three checks: hinge inertia, gravity sign, passive overlay |
| `step0_opensim.py` | Step 0 (stage 2, **conda env**) — analytical ↔ OpenSim consistency; saves npz |
| `plot_stage2.py` | stage-2 figures (**venv**) — OpenSim overlay + Moco-vs-CasADi |
| `env_check.py` | dependency version print |

## Tuning (all in `config.py`)

- **Perturbation**: `theta0`, `delta_list`, `process_noise_std`.
- **Controller**: `Kp`, `Kd`, `lqr_Q`, `lqr_R`, `controller`.
- **Optimal-control cost**: `oc_objective` = `"effort"` (min ∫τ²) or `"time"` (min T); `oc_horizon`, `oc_nodes`.
- **Recovery criteria**: `theta_recover_tol`, `thetadot_recover_tol`, `fall_angle`, `hold_T`.
- **Physics**: `m`, `L`, `g`, `tau_max` (sets `theta_hold = asin(τ_max/(m g L_c))`).

## Stage 2 — real OpenSim Moco (DONE)

`offline_solve.py` has a working `backend="moco"` path using a real `opensim.MocoStudy`
(OpenSim 4.6, IPOPT 3.14 + MUMPS). It builds an OpenSim model (PinJoint + body with matching
inertia + CoordinateActuator) from the same `config.CFG`, solves the same effort-optimal
problem, and the result is **numerically identical** to the CasADi solution (max\|Δτ\| = 0,
max\|Δθ\| ≈ 2e-10 rad). Steps B & C are unchanged and give the same gap with either τ*.

### Environment (this machine used micromamba; Miniconda works the same)

```bash
# OpenSim's python bindings are conda-only and need python 3.11 + numpy 2.4 (opensim 4.6 = py311np24)
micromamba create -y -n exo -c opensim-org -c conda-forge python=3.11 numpy=2.4 opensim=4.6 scipy matplotlib
# (or: conda create -n exo -c opensim-org -c conda-forge python=3.11 numpy=2.4 opensim=4.6 scipy matplotlib)
```

### Run stage 2

```bash
# in the conda env -- OpenSim compute only (no scipy/matplotlib calls there; see note below)
python src/step0_opensim.py                           # analytical <-> OpenSim consistency  -> npz
python src/offline_solve.py --backend moco --no-plot  # real Moco solve  -> results/offline_traj_moco.npz
# back in the venv -- plotting + (optionally) transfer with the Moco reference
python src/plot_stage2.py                             # -> step0_opensim.png, stepA_moco_vs_casadi.png
python src/run_experiment.py --ref results/offline_traj_moco.npz   # Steps B/C driven by real Moco
```

### Two Windows/conda gotchas handled in code

1. **DLL clash (scipy/matplotlib ↔ OpenSim)**: in the OpenSim conda env, calling
   `scipy.integrate.solve_ivp` or `matplotlib` after OpenSim's BLAS is loaded hard-crashes the
   process. So the conda-side scripts use a numpy-only RK4 (`analytical.simulate_rk4`) and never
   plot — figures are drawn later in the venv from saved `.npz`.
2. **Moco IPOPT plugin (WIN32 182)**: the opensim-4.6 conda package ships two mismatched
   `casadi.dll` copies, so Moco's `casadi_nlpsol_ipopt` plugin won't load. `offline_solve.setup_moco_dlls()`
   preloads the bundled `Library/casadi/casadi` set via `ctypes` before OpenSim imports its own
   casadi, which resolves it. It is a no-op outside that env.
