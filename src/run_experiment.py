"""Steps B & C -- sweep the initial-condition perturbation delta and compare:

  * Step B (open loop):  replay the offline tau*(t) as pure FEEDFORWARD. Nominal (delta=0)
    roughly succeeds; as |delta| grows the unstable pendulum falls -> the transfer gap.
  * Step C (closed loop): track the same reference with simple feedback (PD around the
    reference, optionally LQR about upright). Recovers over a much wider delta range.

Evaluation horizons (deliberately different, and physically honest):
  * open loop is judged at the END OF THE PLAN (t = T_ref): the feedforward has no plan
    beyond the horizon, so "success" = the plan landed it at upright by T_ref.
  * closed loop is judged after an ADDITIONAL hold period (t = T_ref + hold_T): the
    controller stays active, so we require it to still be upright -> it HOLDS, not merely
    passes through upright.

Usage:
    python run_experiment.py            # Steps B and C + summary figure + summary.md
    python run_experiment.py --step b   # Step B only (open-loop failure)
    python run_experiment.py --step c   # Step C only (assumes Step B already characterised)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analytical
import mujoco_sim
import offline_solve
from config import CFG

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# ------------------------------------------------------------------------- single runs
def run_one(cfg, ref, theta0, mode, model=None, data=None, noise_std=None):
    """One MuJoCo rollout from a perturbed initial angle under the chosen control mode."""
    if mode == "feedforward":
        ctrl = mujoco_sim.make_feedforward(ref)
        T_total = ref["T"]                       # open loop: judged at end of the plan
    elif mode == "pd":
        ctrl = mujoco_sim.make_pd(ref, cfg)
        T_total = ref["T"] + cfg.hold_T          # closed loop: must also HOLD
    elif mode == "lqr":
        ctrl = mujoco_sim.make_lqr(cfg)
        T_total = ref["T"] + cfg.hold_T
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return mujoco_sim.rollout(cfg, [theta0, cfg.thetadot0], ctrl, T_total,
                              noise_std=noise_std, model=model, data=data)


def sweep(cfg, ref, mode, noise_std=None):
    """Sweep delta_list for one control mode; return list of per-delta records."""
    model, data = mujoco_sim.build_model(cfg)     # reuse one model for the whole sweep
    out_list = []
    for d in cfg.delta_list:
        out = run_one(cfg, ref, cfg.theta0 + d, mode, model=model, data=data, noise_std=noise_std)
        out_list.append({"delta": float(d), "recovered": out["recovered"],
                         "fell": out["fell"], "theta_end": float(out["theta"][-1]),
                         "out": out})
    return out_list


def _contiguous_range(res, key):
    """Contiguous delta interval containing the nominal over which key(record) is True."""
    rs = sorted(res, key=lambda r: r["delta"])
    deltas = [r["delta"] for r in rs]
    ok = [bool(key(r)) for r in rs]
    i0 = min(range(len(deltas)), key=lambda i: abs(deltas[i]))
    if not ok[i0]:
        return None
    lo = hi = i0
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    while hi + 1 < len(deltas) and ok[hi + 1]:
        hi += 1
    return (deltas[lo], deltas[hi])


def recoverable_range(res):
    """Delta interval over which the mode RECOVERS (reaches & holds upright within tol)."""
    return _contiguous_range(res, lambda r: r["recovered"])


def survival_range(res):
    """Delta interval over which the pendulum does NOT fall (|theta| stays < pi/2).

    This is the intuitive open-loop 'breaks = falls over' threshold (Step B headline)."""
    return _contiguous_range(res, lambda r: not r["fell"])


def tracking_error(cfg, ref, out):
    """Peak |theta(t) - theta*(t)| over the planned horizon [0, T_ref]."""
    mask = out["t"] <= ref["T"] + 1e-9
    th_meas = out["theta"][mask]
    th_ref = np.interp(out["t"][mask], ref["t"], ref["theta"])
    return float(np.max(np.abs(th_meas - th_ref)))


def _fmt_range(rng):
    return "none" if rng is None else f"[{rng[0]:+.3f}, {rng[1]:+.3f}] rad"


def pick_demo_delta(cfg, ol_fall_range):
    """Smallest delta in the sweep just BEYOND the open-loop FALL threshold (so open loop
    falls there) -- the headline delta for the summary figure."""
    hi = ol_fall_range[1] if ol_fall_range else 0.0
    cands = [d for d in cfg.delta_list if d > hi + 1e-9]
    if cands:
        return min(cands)
    return max(cfg.delta_list)


# ------------------------------------------------------------------------------ Step B
def step_b(cfg, ref):
    print("=" * 68)
    print("STEP B  --  open-loop feedforward replay of tau*(t)  (the deliberate failure)")
    print("=" * 68)
    res = sweep(cfg, ref, "feedforward")
    fall_rng = survival_range(res)     # headline: |delta| beyond which it FALLS
    rec_rng = recoverable_range(res)   # deeper: |delta| it still returns to upright
    print(f"  nominal (delta=0): fell = "
          f"{next(r['fell'] for r in res if r['delta'] == 0.0)}, "
          f"recovered = {next(r['recovered'] for r in res if r['delta'] == 0.0)}")
    print(f"  open-loop FALL threshold (no fall within horizon): {_fmt_range(fall_rng)}")
    print(f"  open-loop strict-RECOVERY threshold (returns to upright): {_fmt_range(rec_rng)}")
    print(f"  -> open loop has NO error correction, so 'returns to upright' collapses to "
          f"delta~0; even before it falls it has already diverged from the plan.")
    print("\n  delta -> outcome (open loop):")
    for r in sorted(res, key=lambda r: r["delta"]):
        tag = "recover" if r["recovered"] else ("FELL" if r["fell"] else "drift(no-fall)")
        print(f"    delta={r['delta']:+.3f}  theta_end={r['theta_end']:+.3f}  {tag}")
    return res, fall_rng, rec_rng


def plot_step_b(cfg, ref, res, fall_rng):
    demo = pick_demo_delta(cfg, fall_rng)
    hi = fall_rng[1] if fall_rng else 0.0
    lo = fall_rng[0] if fall_rng else 0.0
    big_pos = min(max(cfg.delta_list), round(2 * hi, 3) if hi > 0 else 0.3)
    big_neg = max(min(cfg.delta_list), round(2 * lo, 3) if lo < 0 else -0.3)
    show = sorted({big_neg, 0.0, hi, big_pos})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for d in show:
        rec = next((r for r in res if abs(r["delta"] - d) < 1e-9), None)
        if rec is None:
            continue
        o = rec["out"]
        tag = "recover" if rec["recovered"] else ("FELL" if rec["fell"] else "drift(no-fall)")
        ax[0].plot(o["t"], o["theta"], lw=2, label=f"delta={d:+.2f} ({tag})")
    ax[0].axhline(cfg.fall_angle, color="gray", ls=":", lw=1, label="+-pi/2 (fall)")
    ax[0].axhline(-cfg.fall_angle, color="gray", ls=":", lw=1)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("theta [rad]")
    ax[0].set_title("Open-loop replay: nominal recovers, perturbed falls")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    rs = sorted(res, key=lambda r: r["delta"])
    ds = [r["delta"] for r in rs]
    surv = [1 if not r["fell"] else 0 for r in rs]      # matches the fall band below
    ax[1].plot(ds, surv, "o-", color="tab:blue")
    if fall_rng:
        ax[1].axvspan(fall_rng[0], fall_rng[1], color="tab:green", alpha=0.15,
                      label=f"no-fall band {_fmt_range(fall_rng)}")
    ax[1].set_xlabel("delta [rad]"); ax[1].set_ylabel("survived (1) / fell (0)")
    ax[1].set_title("Open-loop survival vs perturbation")
    ax[1].set_yticks([0, 1]); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.suptitle("Step B: the open-loop optimal solution does NOT transfer under perturbation")
    fig.tight_layout()
    out_png = os.path.join(RESULTS, "stepB_openloop.png")
    fig.savefig(out_png, dpi=130)
    print(f"\n  saved figure -> {out_png}")
    return demo


# ------------------------------------------------------------------------------ Step C
def step_c(cfg, ref, controllers=("pd",)):
    print("=" * 68)
    print(f"STEP C  --  closed-loop feedback ({', '.join(controllers)})  (close the gap)")
    print("=" * 68)
    out = {}
    for mode in controllers:
        res = sweep(cfg, ref, mode)
        rng = recoverable_range(res)
        nom = next(r for r in res if r["delta"] == 0.0)
        # nominal (matched-IC) fidelity: how well the closed loop reproduces the offline plan
        peak_nom = tracking_error(cfg, ref, nom["out"])
        # perturbed deviation: dominated by the deliberate initial offset |delta|, then driven
        # back to upright -- reported for context, not as a controller "error"
        peak_pert = max((tracking_error(cfg, ref, r["out"]) for r in res if r["recovered"]),
                        default=float("nan"))
        out[mode] = {"res": res, "range": rng, "peak_nom": peak_nom, "peak_pert": peak_pert}
        note = "(tracks reference)" if mode == "pd" else "(regulates upright, not tracking)"
        print(f"  [{mode}] recover+hold range: {_fmt_range(rng)}  {note}")
        print(f"        nominal tracking error (delta=0) = {peak_nom:.2e} rad ; "
              f"max perturbed deviation = {peak_pert:.3f} rad (~max recovered |delta|)")
    return out


# --------------------------------------------------------------------- summary figure
def summary_figure(cfg, ref, ol_res, ol_range, cl, demo):
    pd_res = cl["pd"]["res"]
    pd_range = cl["pd"]["range"]

    def get(res, d):
        return next((r for r in res if abs(r["delta"] - d) < 1e-9), None)

    ol_nom = get(ol_res, 0.0)
    ol_pert = get(ol_res, demo)
    cl_pert = get(pd_res, demo)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (a) theta(t)
    a = ax[0, 0]
    a.plot(ol_nom["out"]["t"], ol_nom["out"]["theta"], lw=2, color="tab:blue",
           label="open-loop nominal (delta=0): recovers")
    a.plot(ol_pert["out"]["t"], ol_pert["out"]["theta"], lw=2, color="tab:red",
           label=f"open-loop perturbed (delta={demo:+.2f}): FALLS")
    a.plot(cl_pert["out"]["t"], cl_pert["out"]["theta"], lw=2, color="tab:green",
           label=f"closed-loop perturbed (delta={demo:+.2f}): recovers")
    a.plot(ref["t"], ref["theta"], "k:", lw=1.2, label="reference theta*")
    a.axvline(ref["T"], color="gray", ls="--", lw=1)
    a.axhline(cfg.fall_angle, color="gray", ls=":", lw=0.8)
    a.set_xlabel("t [s]"); a.set_ylabel("theta [rad]")
    a.set_title("(a) angle: the gap and its fix"); a.legend(fontsize=8); a.grid(alpha=0.3)

    # (b) torque(t)
    b = ax[0, 1]
    b.plot(ol_pert["out"]["t"], ol_pert["out"]["tau"], lw=2, color="tab:red",
           label="open-loop perturbed tau")
    b.plot(cl_pert["out"]["t"], cl_pert["out"]["tau"], lw=2, color="tab:green",
           label="closed-loop perturbed tau")
    b.plot(ref["t"], ref["tau"], "k:", lw=1.2, label="feedforward tau*")
    b.axhline(cfg.tau_max, color="gray", ls=":"); b.axhline(-cfg.tau_max, color="gray", ls=":")
    b.set_xlabel("t [s]"); b.set_ylabel("tau [N*m]")
    b.set_title("(b) torque (note +-tau_max saturation)"); b.legend(fontsize=8); b.grid(alpha=0.3)

    # (c) phase portrait
    c = ax[1, 0]
    c.plot(ol_nom["out"]["theta"], ol_nom["out"]["thetadot"], lw=2, color="tab:blue",
           label="OL nominal")
    c.plot(ol_pert["out"]["theta"], ol_pert["out"]["thetadot"], lw=2, color="tab:red",
           label="OL perturbed")
    c.plot(cl_pert["out"]["theta"], cl_pert["out"]["thetadot"], lw=2, color="tab:green",
           label="CL perturbed")
    c.plot(0, 0, "k*", ms=12)
    c.set_xlabel("theta [rad]"); c.set_ylabel("thetadot [rad/s]")
    c.set_title("(c) phase portrait"); c.legend(fontsize=8); c.grid(alpha=0.3)

    # (d) recovery vs delta, open vs closed
    d = ax[1, 1]
    ds = [r["delta"] for r in sorted(ol_res, key=lambda r: r["delta"])]
    ol_rc = [1 if not r["fell"] else 0 for r in sorted(ol_res, key=lambda r: r["delta"])]
    pd_rc = [1 if r["recovered"] else 0 for r in sorted(pd_res, key=lambda r: r["delta"])]
    d.plot(ds, ol_rc, "o-", color="tab:red", label="open loop: survives (no fall)")
    d.plot(ds, pd_rc, "s-", color="tab:green", label="closed loop (PD): recovers+holds")
    if ol_range:
        d.axvspan(ol_range[0], ol_range[1], color="tab:red", alpha=0.12)
    if pd_range:
        d.axvspan(pd_range[0], pd_range[1], color="tab:green", alpha=0.10)
    d.set_xlabel("delta [rad]"); d.set_ylabel("recovered (1) / fell (0)")
    d.set_title("(d) recoverable range: closed >> open"); d.set_yticks([0, 1])
    d.legend(fontsize=8); d.grid(alpha=0.3)

    fig.suptitle("Offline (CasADi) -> Online (MuJoCo): open-loop fails, feedback recovers",
                 fontsize=13)
    fig.tight_layout()
    out_png = os.path.join(RESULTS, "summary.png")
    fig.savefig(out_png, dpi=130)
    print(f"  saved summary figure -> {out_png}")


def write_summary_md(cfg, ref, ol_fall_range, ol_rec_range, cl, demo):
    pd_range = cl["pd"]["range"]
    pd_peak = cl["pd"]["peak_nom"]
    pd_pert = cl["pd"]["peak_pert"]

    def width(r):
        return 0.0 if r is None else (r[1] - r[0])

    factor = (width(pd_range) / width(ol_fall_range)
              if ol_fall_range and width(ol_fall_range) > 0 else float("inf"))
    grid_lo, grid_hi = min(cfg.delta_list), max(cfg.delta_list)
    edge = pd_range and (abs(pd_range[0] - grid_lo) < 1e-9 or abs(pd_range[1] - grid_hi) < 1e-9)
    edge_note = (f" NOTE: a boundary reaches the swept delta edge, so the true closed-loop "
                 f"basin is even wider -- the authority limit is roughly |theta0+delta| < "
                 f"theta_hold, i.e. delta in [{-(cfg.theta_hold + cfg.theta0):+.2f}, "
                 f"{cfg.theta_hold - cfg.theta0:+.2f}] rad." if edge else "")
    lines = [
        "# MVT summary -- offline (CasADi) -> online (MuJoCo) transfer gap",
        "",
        f"- Backend: **CasADi direct collocation** (Hermite-Simpson), objective "
        f"`{cfg.oc_objective}`, horizon {ref['T']:.2f}s.",
        f"- Physics (shared config): m={cfg.m} kg, L={cfg.L} m, g={cfg.g}, "
        f"tau_max={cfg.tau_max} N*m; I={cfg.I:.3f}, theta_hold={cfg.theta_hold:.3f} rad, "
        f"unstable rate omega={cfg.omega_unstable:.2f} rad/s.",
        f"- Nominal plan: theta0={cfg.theta0} rad -> upright.",
        "",
        "## Headline numbers",
        "",
        f"- **Open-loop FALL threshold**: open loop avoids falling only for "
        f"delta in {_fmt_range(ol_fall_range)}; beyond that the pendulum topples.",
        f"- **Open-loop strict-recovery threshold**: it only returns to (and the plan only "
        f"lands at) upright for delta in {_fmt_range(ol_rec_range)} -- i.e. ~0, because "
        f"open loop has zero error correction and the instability amplifies any mismatch by "
        f"cosh(omega*T)={np.cosh(cfg.omega_unstable * ref['T']):.0f}.",
        f"- **Closed-loop (PD) recover+hold range**: {_fmt_range(pd_range)} "
        f"-- about **{factor:.1f}x wider** than the open-loop fall threshold (and it also "
        f"*holds* upright afterwards, which open loop never does).{edge_note}",
        f"- **Tracking fidelity (PD vs reference, matched IC delta=0)**: peak "
        f"|theta - theta*| = {pd_peak:.2e} rad -- with no perturbation the closed loop "
        f"reproduces the offline plan almost exactly. Under perturbation the trajectory "
        f"necessarily starts |delta| from the plan and is driven back to upright "
        f"(max perturbed deviation over recovered runs ~ {pd_pert:.3f} rad).",
        f"- Headline perturbation in the figure: delta={demo:+.3f} rad "
        f"-- open loop FALLS, closed loop recovers.",
    ]
    if "lqr" in cl:
        lines.append(f"- LQR recover+hold range: {_fmt_range(cl['lqr']['range'])}.")
    moco_npz = os.path.join(RESULTS, "offline_traj_moco.npz")
    if os.path.exists(moco_npz):
        c = offline_solve.load_traj(offline_solve.TRAJ_NPZ)
        mo = offline_solve.load_traj(moco_npz)
        tg = np.linspace(0.0, min(c["T"], mo["T"]), 400)
        dtau = float(np.max(np.abs(np.interp(tg, c["t"], c["tau"]) - np.interp(tg, mo["t"], mo["tau"]))))
        lines.append(f"- **Stage 2 (real OpenSim Moco)**: the same problem solved with "
                     f"`opensim.MocoStudy` (IPOPT+MUMPS) gives a tau* matching CasADi to "
                     f"max|diff| = {dtau:.2e} N*m, so Steps B/C are identical with either backend.")
    lines += [
        "",
        "## Interpretation",
        "",
        "The offline optimal torque is open-loop optimal *only for the exact initial "
        "condition it was planned for*. Because the upright is exponentially unstable "
        f"(rate omega={cfg.omega_unstable:.2f} rad/s), any initial mismatch grows and the "
        "fixed feedforward cannot correct it. Simple feedback (PD around the same "
        "reference) closes the loop and restores recovery over a much wider basin -- "
        "exactly the offline->online transfer lesson this MVT was built to expose.",
        "",
        "Figures: `results/summary.png` (headline), `results/stepB_openloop.png`, "
        "`results/stepA_offline.png`, `results/step0_consistency.png`.",
        "",
    ]
    out_md = os.path.join(RESULTS, "summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  saved summary report -> {out_md}")


# ---------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["b", "c", "all"], default="all")
    ap.add_argument("--lqr", action="store_true", help="also evaluate the LQR controller")
    ap.add_argument("--ref", default=offline_solve.TRAJ_NPZ,
                    help="offline trajectory .npz to transfer (default: CasADi; pass "
                         "results/offline_traj_moco.npz to drive Steps B/C with the real Moco solution)")
    args = ap.parse_args()

    cfg = CFG
    os.makedirs(RESULTS, exist_ok=True)
    if os.path.exists(args.ref):
        ref = offline_solve.load_traj(args.ref)
        print(f"loaded offline reference (backend={ref['backend']}, T={ref['T']:.2f}s) "
              f"from {os.path.basename(args.ref)}\n")
    else:
        print("offline trajectory not found -- solving now (CasADi)\n")
        ref = offline_solve.solve_offline(cfg)
        offline_solve.save_traj(ref)

    if args.step in ("b", "all"):
        ol_res, ol_fall_range, ol_rec_range = step_b(cfg, ref)
        demo = plot_step_b(cfg, ref, ol_res, ol_fall_range)
    if args.step in ("c", "all"):
        controllers = ("pd", "lqr") if args.lqr else ("pd",)
        cl = step_c(cfg, ref, controllers)
        if args.step == "all":
            summary_figure(cfg, ref, ol_res, ol_fall_range, cl, demo)
            write_summary_md(cfg, ref, ol_fall_range, ol_rec_range, cl, demo)


if __name__ == "__main__":
    main()
