"""Step A -- offline optimal recovery (trajectory optimization).

Produces the open-loop optimal torque tau*(t) that drives the pendulum from the perturbed
initial tilt (theta0, 0) back to upright (0, 0) subject to |tau| <= tau_max.

Backend is pluggable:
  * 'casadi' (stage 1, default) -- direct collocation (Hermite-Simpson) with IPOPT.
  * 'moco'   (stage 2)          -- real OpenSim MocoStudy (filled in once OpenSim installs).

The CasADi dynamics are built from the SAME expression as analytical.thetaddot (mass, g, Lc,
I all come from config.CFG), so the offline model is identical to the analytical ODE and the
MuJoCo model -- this is the third leg of the Step-0 three-way consistency. We additionally
re-integrate tau*(t) through the high-accuracy analytical ODE as a sanity check.

Objective is switchable from config: 'effort' (min integral tau^2, smooth, easy for PD to
track) or 'time' (min final time, ~bang-bang).
"""
from __future__ import annotations

import os

import numpy as np

from config import CFG, Config

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TRAJ_NPZ = os.path.join(RESULTS, "offline_traj.npz")


# ============================================================ CasADi direct collocation
def _solve_casadi(cfg: Config) -> dict:
    import casadi as ca

    N = cfg.oc_nodes - 1                      # number of intervals
    theta0, thetadot0 = cfg.theta0, cfg.thetadot0
    free_time = (cfg.oc_objective == "time")

    opti = ca.Opti()
    X = opti.variable(2, N + 1)               # node states [theta; thetadot]
    U = opti.variable(1, N + 1)               # node controls tau
    Xm = opti.variable(2, N)                  # interval-midpoint states
    Um = opti.variable(1, N)                  # interval-midpoint controls

    if free_time:
        T = opti.variable()
        opti.subject_to(T > 0.1)
        opti.set_initial(T, cfg.oc_horizon)
    else:
        T = cfg.oc_horizon
    h = T / N

    # shared EOM (identical to analytical.thetaddot, with casadi.sin)
    def f(x, u):
        return ca.vertcat(x[1],
                          (cfg.m * cfg.g * cfg.Lc * ca.sin(x[0]) + u) / cfg.I)

    # Hermite-Simpson (separated form) collocation defects + Simpson-quadrature effort cost
    J = 0
    for k in range(N):
        fk = f(X[:, k], U[:, k])
        fk1 = f(X[:, k + 1], U[:, k + 1])
        fmid = f(Xm[:, k], Um[:, k])
        # Hermite interpolation pins the midpoint state
        opti.subject_to(Xm[:, k] == 0.5 * (X[:, k] + X[:, k + 1]) + (h / 8.0) * (fk - fk1))
        # Simpson defect couples node states through the midpoint slope
        opti.subject_to(X[:, k + 1] - X[:, k] == (h / 6.0) * (fk + 4.0 * fmid + fk1))
        J += (h / 6.0) * (U[0, k] ** 2 + 4.0 * Um[0, k] ** 2 + U[0, k + 1] ** 2)

    # torque saturation -- the SAME +-tau_max enforced in analytical & MuJoCo
    opti.subject_to(opti.bounded(-cfg.tau_max, U, cfg.tau_max))
    opti.subject_to(opti.bounded(-cfg.tau_max, Um, cfg.tau_max))

    # boundary conditions: start tilted at rest, end perfectly upright at rest
    opti.subject_to(X[:, 0] == ca.vertcat(theta0, thetadot0))
    opti.subject_to(X[:, N] == ca.vertcat(0.0, 0.0))

    opti.minimize(T if free_time else J)

    # initial guess: linear theta sweep, matching constant velocity, zero torque
    th_guess = np.linspace(theta0, 0.0, N + 1)
    opti.set_initial(X[0, :], th_guess)
    opti.set_initial(X[1, :], (0.0 - theta0) / float(cfg.oc_horizon))
    opti.set_initial(U, 0.0)
    opti.set_initial(Xm[0, :], 0.5 * (th_guess[:-1] + th_guess[1:]))
    opti.set_initial(Xm[1, :], (0.0 - theta0) / float(cfg.oc_horizon))
    opti.set_initial(Um, 0.0)

    opti.solver("ipopt", {"print_time": False},
                {"print_level": 0, "max_iter": 3000, "tol": 1e-8})
    sol = opti.solve()

    T_val = float(sol.value(T)) if free_time else float(T)
    Xn = np.array(sol.value(X))
    Un = np.array(sol.value(U)).reshape(-1)
    Xmn = np.array(sol.value(Xm))
    Umn = np.array(sol.value(Um)).reshape(-1)
    t_nodes = np.linspace(0.0, T_val, N + 1)

    # build a fine reference grid by interleaving nodes and midpoints (2N+1 points)
    t_f, th_f, thd_f, u_f = [], [], [], []
    for k in range(N):
        t_f.append(t_nodes[k]); th_f.append(Xn[0, k]); thd_f.append(Xn[1, k]); u_f.append(Un[k])
        tm = 0.5 * (t_nodes[k] + t_nodes[k + 1])
        t_f.append(tm); th_f.append(Xmn[0, k]); thd_f.append(Xmn[1, k]); u_f.append(Umn[k])
    t_f.append(t_nodes[-1]); th_f.append(Xn[0, -1]); thd_f.append(Xn[1, -1]); u_f.append(Un[-1])

    return {
        "t": np.array(t_f), "theta": np.array(th_f),
        "thetadot": np.array(thd_f), "tau": np.array(u_f),
        "T": T_val, "objective": cfg.oc_objective,
        "cost_effort": float(np.trapezoid(Un ** 2, t_nodes)),
        "backend": "casadi",
    }


# ====================================================================== Moco (stage 2)
def setup_moco_dlls() -> bool:
    """Work around the OpenSim 4.6 Windows conda packaging bug.

    Moco's CasADi/IPOPT plugin fails to load (WIN32 182 = invalid ordinal) because osimMoco
    binds a different casadi.dll than the one the `casadi_nlpsol_ipopt.dll` plugin was built
    against (the env ships two copies: Library/bin and Library/casadi/casadi). Fix: add the
    bundled casadi/ipopt dirs to the DLL search path, set CASADIPATH, and PRELOAD the matching
    casadi.dll + ipopt-3.dll + plugin via ctypes BEFORE OpenSim imports its own casadi, so
    every component binds to one consistent set. No-op when the bundled dir is absent (venv).
    """
    import sys
    import ctypes
    lib = os.path.join(sys.prefix, "Library")
    cas = os.path.join(lib, "casadi", "casadi")
    ipo = os.path.join(lib, "ipopt", "bin")
    binp = os.path.join(lib, "bin")
    if not os.path.isdir(cas):
        return False
    for d in (cas, ipo, binp):
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    os.environ["CASADIPATH"] = cas
    for name in ("ipopt-3.dll", "casadi.dll", "casadi_nlpsol_ipopt.dll"):
        for d in (cas, ipo, binp):
            fp = os.path.join(d, name)
            if os.path.exists(fp):
                try:
                    ctypes.WinDLL(fp)
                except OSError:
                    pass
                break
    return True


def build_opensim_model(cfg: Config):
    """Build an OpenSim model that matches config.CFG EXACTLY (stage-2 Moco backend).

    OpenSim is y-up with gravity (0, -g, 0). The rod lies along the body +y axis with its
    COM at (0, Lc, 0), so at theta=0 the COM is straight above the hinge (unstable). A
    PinJoint rotates about z; for a small rotation theta the gravitational torque about z is
    +m g Lc sin(theta) -- identical to the analytical EOM. Inertia about the COM is set to
    (1/12) m L^2 on the two bending axes, so parallel-axis gives (1/3) m L^2 about the hinge.
    """
    import opensim as osim

    model = osim.Model()
    model.setName("inverted_pendulum")
    model.setGravity(osim.Vec3(0.0, -cfg.g, 0.0))

    I_com = cfg.I_com
    inertia = osim.Inertia(I_com, max(1e-6, 1e-3 * I_com), I_com)  # Ixx, Iyy(axial~0), Izz
    pole = osim.Body("pole", cfg.m, osim.Vec3(0.0, cfg.Lc, 0.0), inertia)
    model.addBody(pole)

    pin = osim.PinJoint("hinge", model.getGround(), osim.Vec3(0), osim.Vec3(0),
                        pole, osim.Vec3(0), osim.Vec3(0))
    model.addJoint(pin)
    coord = pin.updCoordinate()
    coord.setName("theta")
    coord.setRangeMin(-3.2)
    coord.setRangeMax(3.2)

    act = osim.CoordinateActuator("theta")
    act.setName("tau")
    act.setOptimalForce(1.0)            # generalized force = control, so control == torque
    act.setMinControl(-cfg.tau_max)
    act.setMaxControl(cfg.tau_max)
    model.addForce(act)

    model.finalizeConnections()
    return model


def opensim_passive(cfg: Config, theta_small: float, T: float, sample_dt: float = 0.02):
    """Zero-torque forward simulation in OpenSim -- the stage-2 model-consistency stimulus.

    sample_dt only sets how finely we read theta(t) for the overlay (the integrator is
    adaptive RungeKuttaMerson). 50 points over 1 s is plenty to verify the model.
    """
    import opensim as osim
    osim.Logger.setLevelString("Error")        # silence the per-integrate Manager spam
    model = build_opensim_model(cfg)
    state = model.initSystem()
    coord = model.getCoordinateSet().get("theta")
    coord.setValue(state, float(theta_small))
    coord.setSpeedValue(state, 0.0)
    manager = osim.Manager(model)
    state.setTime(0.0)
    manager.initialize(state)
    n = int(round(T / sample_dt))
    ts = np.zeros(n + 1)
    ths = np.zeros(n + 1)
    ths[0] = theta_small
    for k in range(1, n + 1):
        state = manager.integrate(k * sample_dt)
        ts[k] = k * sample_dt
        ths[k] = coord.getValue(state)
    return ts, ths


def _solve_moco(cfg: Config) -> dict:
    setup_moco_dlls()                          # MUST run before OpenSim loads its casadi.dll
    import opensim as osim
    osim.Logger.setLevelString("Error")        # keep stdout to the IPOPT summary only

    model = build_opensim_model(cfg)
    study = osim.MocoStudy()
    study.setName("recovery")
    problem = study.updProblem()
    problem.setModelAsCopy(model)

    free_time = (cfg.oc_objective == "time")
    if free_time:
        problem.setTimeBounds(0.0, [0.1, 2.0])
    else:
        problem.setTimeBounds(0.0, cfg.oc_horizon)

    # start tilted at rest, end upright at rest; same torque saturation as CasADi/analytical
    problem.setStateInfo("/jointset/hinge/theta/value", [-3.2, 3.2], cfg.theta0, 0.0)
    problem.setStateInfo("/jointset/hinge/theta/speed", [-50.0, 50.0], cfg.thetadot0, 0.0)
    problem.setControlInfo("/forceset/tau", [-cfg.tau_max, cfg.tau_max])

    if free_time:
        problem.addGoal(osim.MocoFinalTimeGoal("time", 1.0))
    else:
        problem.addGoal(osim.MocoControlGoal("effort", 1.0))  # minimize integral tau^2

    solver = study.initCasADiSolver()
    solver.set_num_mesh_intervals(cfg.oc_nodes - 1)          # Hermite-Simpson, like our CasADi
    solver.set_optim_convergence_tolerance(1e-6)

    solution = study.solve()
    if not solution.success():
        solution.unseal()   # allow reading even if the solver did not fully converge

    t = np.asarray(solution.getTimeMat()).flatten()
    theta = np.asarray(solution.getStateMat("/jointset/hinge/theta/value")).flatten()
    thetadot = np.asarray(solution.getStateMat("/jointset/hinge/theta/speed")).flatten()
    tau = np.asarray(solution.getControlMat("/forceset/tau")).flatten()
    return {
        "t": t, "theta": theta, "thetadot": thetadot, "tau": tau,
        "T": float(t[-1]), "objective": cfg.oc_objective,
        "cost_effort": float(np.trapezoid(tau ** 2, t)), "backend": "moco",
        "moco_success": bool(solution.success()),
    }


# ============================================================================= dispatch
def solve_offline(cfg: Config = CFG, backend: str | None = None) -> dict:
    backend = backend or "casadi"
    if backend == "casadi":
        return _solve_casadi(cfg)
    if backend == "moco":
        return _solve_moco(cfg)
    raise ValueError(f"unknown backend {backend!r}")


def save_traj(ref: dict, path: str = TRAJ_NPZ) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, t=ref["t"], theta=ref["theta"], thetadot=ref["thetadot"],
             tau=ref["tau"], T=ref["T"], objective=ref["objective"], backend=ref["backend"])


def load_traj(path: str = TRAJ_NPZ) -> dict:
    d = np.load(path, allow_pickle=True)
    return {"t": d["t"], "theta": d["theta"], "thetadot": d["thetadot"], "tau": d["tau"],
            "T": float(d["T"]), "objective": str(d["objective"]), "backend": str(d["backend"])}


# =================================================================== run as a script
def _compare_moco_casadi(ref_moco):
    """Overlay the Moco solution against the CasADi solution (must already exist)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not os.path.exists(TRAJ_NPZ):
        print("  (no CasADi trajectory on disk to compare against -- run --backend casadi first)")
        return
    cas = load_traj(TRAJ_NPZ)
    # compare on a common grid
    tg = np.linspace(0.0, min(ref_moco["T"], cas["T"]), 400)
    tau_m = np.interp(tg, ref_moco["t"], ref_moco["tau"])
    tau_c = np.interp(tg, cas["t"], cas["tau"])
    th_m = np.interp(tg, ref_moco["t"], ref_moco["theta"])
    th_c = np.interp(tg, cas["t"], cas["theta"])
    print(f"  Moco vs CasADi: max|tau diff| = {np.max(np.abs(tau_m - tau_c)):.4f} N*m, "
          f"max|theta diff| = {np.max(np.abs(th_m - th_c)):.4e} rad, "
          f"effort cost moco={ref_moco['cost_effort']:.3f} / casadi={cas.get('cost_effort', float('nan'))}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(cas["t"], cas["theta"], lw=2.5, label="CasADi theta*")
    ax[0].plot(ref_moco["t"], ref_moco["theta"], "--", lw=2, label="Moco theta*")
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("angle reference")
    ax[1].plot(cas["t"], cas["tau"], lw=2.5, label="CasADi tau*")
    ax[1].plot(ref_moco["t"], ref_moco["tau"], "--", lw=2, label="Moco tau*")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("tau [N*m]"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("optimal torque")
    fig.suptitle("Stage 2: real OpenSim Moco vs CasADi offline solution (same shared config)")
    fig.tight_layout()
    out = os.path.join(RESULTS, "stepA_moco_vs_casadi.png")
    fig.savefig(out, dpi=130)
    print(f"  saved comparison -> {out}")


def main():
    import argparse
    import analytical

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["casadi", "moco"], default="casadi")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip matplotlib (required in the stage-2 OpenSim conda env, where "
                         "matplotlib clashes with OpenSim's DLLs); plot later in the venv")
    args = ap.parse_args()
    backend = args.backend

    cfg = CFG
    os.makedirs(RESULTS, exist_ok=True)
    print("=" * 68)
    print(f"STEP A  --  offline optimal solve (backend={backend}, objective={cfg.oc_objective})")
    print("=" * 68)

    ref = solve_offline(cfg, backend=backend)
    out_npz = TRAJ_NPZ if backend == "casadi" else os.path.join(RESULTS, "offline_traj_moco.npz")
    save_traj(ref, out_npz)
    if ref.get("moco_success") is not None:
        print(f"  Moco solver success = {ref['moco_success']}")
    print(f"  solved: horizon T = {ref['T']:.4f} s, nodes = {cfg.oc_nodes}")
    print(f"  effort cost  integral tau^2 dt = {ref['cost_effort']:.4f}")
    print(f"  tau* range = [{ref['tau'].min():.3f}, {ref['tau'].max():.3f}] N*m "
          f"(limit +-{cfg.tau_max})  -> "
          f"{'SATURATES' if np.max(np.abs(ref['tau'])) > 0.999 * cfg.tau_max else 'within limit'}")

    # ---- sanity: re-integrate tau*(t) through the high-accuracy analytical ODE ------
    tg, ug = ref["t"], ref["tau"]
    tau_func = lambda t, th, thd: float(np.interp(t, tg, ug))   # noqa: E731
    # numpy-only RK4 (no scipy): keeps this path safe in the stage-2 OpenSim conda env
    reint = analytical.simulate_rk4([cfg.theta0, cfg.thetadot0], tau_func, ref["T"], cfg)
    thf, thdf = reint["theta"][-1], reint["thetadot"][-1]
    print(f"  re-integration of tau* through analytical ODE -> "
          f"theta(T)={thf:+.4f} rad, thetadot(T)={thdf:+.4f} rad/s")
    # collocation states vs faithful re-integration (discretization error)
    th_ref_on = np.interp(reint["t"], tg, ref["theta"])
    coll_err = float(np.max(np.abs(reint["theta"] - th_ref_on)))
    print(f"  collocation-vs-reintegration max |theta| error = {coll_err:.2e} rad")
    reaches = abs(thf) < cfg.theta_recover_tol and abs(thdf) < cfg.thetadot_recover_tol
    print(f"  reaches upright (within tol)? {'YES' if reaches else 'NO'}")

    print(f"\n  saved trajectory -> {out_npz}")
    if args.no_plot:
        if backend == "moco":
            print("  (--no-plot) Moco solved & saved; run plot_stage2.py in the venv for figures")
        print("\nSTEP A RESULT:", "PASS -- optimal tau*(t) ready for transfer"
              if reaches else "WARN -- optimal solution did not reach upright; check feasibility")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # ---- plot reference trajectory --------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(ref["t"], ref["theta"], lw=2, label="theta* (collocation)")
    ax[0].plot(reint["t"], reint["theta"], "--", lw=1.5, label="re-integrated")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]"); ax[0].set_title("angle")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ref["t"], ref["thetadot"], lw=2, color="tab:green")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("thetadot [rad/s]"); ax[1].set_title("ang. velocity")
    ax[1].grid(alpha=0.3)
    ax[2].plot(ref["t"], ref["tau"], lw=2, color="tab:red")
    ax[2].axhline(cfg.tau_max, color="gray", ls=":"); ax[2].axhline(-cfg.tau_max, color="gray", ls=":")
    ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("tau [N*m]")
    ax[2].set_title("optimal torque tau*(t)"); ax[2].grid(alpha=0.3)
    fig.suptitle(f"Step A: effort-optimal recovery from theta0={cfg.theta0} rad "
                 f"(T={ref['T']:.2f}s, cost={ref['cost_effort']:.2f})")
    fig.tight_layout()
    out_png = os.path.join(RESULTS, f"stepA_offline_{backend}.png" if backend == "moco"
                           else "stepA_offline.png")
    fig.savefig(out_png, dpi=130)
    print(f"  saved figure     -> {out_png}")

    if backend == "moco":
        _compare_moco_casadi(ref)

    print("\nSTEP A RESULT:", "PASS -- optimal tau*(t) ready for transfer"
          if reaches else "WARN -- optimal solution did not reach upright; check feasibility")


if __name__ == "__main__":
    main()
