# MVT summary -- offline (CasADi) -> online (MuJoCo) transfer gap

- Backend: **CasADi direct collocation** (Hermite-Simpson), objective `effort`, horizon 0.80s.
- Physics (shared config): m=10.0 kg, L=1.0 m, g=9.81, tau_max=30.0 N*m; I=3.333, theta_hold=0.658 rad, unstable rate omega=3.84 rad/s.
- Nominal plan: theta0=0.25 rad -> upright.

## Headline numbers

- **Open-loop FALL threshold**: open loop avoids falling only for delta in [-0.150, +0.150] rad; beyond that the pendulum topples.
- **Open-loop strict-recovery threshold**: it only returns to (and the plan only lands at) upright for delta in [+0.000, +0.000] rad -- i.e. ~0, because open loop has zero error correction and the instability amplifies any mismatch by cosh(omega*T)=11.
- **Closed-loop (PD) recover+hold range**: [-0.500, +0.400] rad -- about **3.0x wider** than the open-loop fall threshold (and it also *holds* upright afterwards, which open loop never does). NOTE: a boundary reaches the swept delta edge, so the true closed-loop basin is even wider -- the authority limit is roughly |theta0+delta| < theta_hold, i.e. delta in [-0.91, +0.41] rad.
- **Tracking fidelity (PD vs reference, matched IC delta=0)**: peak |theta - theta*| = 2.08e-04 rad -- with no perturbation the closed loop reproduces the offline plan almost exactly. Under perturbation the trajectory necessarily starts |delta| from the plan and is driven back to upright (max perturbed deviation over recovered runs ~ 0.604 rad).
- Headline perturbation in the figure: delta=+0.170 rad -- open loop FALLS, closed loop recovers.
- LQR recover+hold range: [-0.500, +0.400] rad.
- **Stage 2 (real OpenSim Moco)**: the same problem solved with `opensim.MocoStudy` (IPOPT+MUMPS) gives a tau* matching CasADi to max|diff| = 1.40e-05 N*m, so Steps B/C are identical with either backend.

## Interpretation

The offline optimal torque is open-loop optimal *only for the exact initial condition it was planned for*. Because the upright is exponentially unstable (rate omega=3.84 rad/s), any initial mismatch grows and the fixed feedforward cannot correct it. Simple feedback (PD around the same reference) closes the loop and restores recovery over a much wider basin -- exactly the offline->online transfer lesson this MVT was built to expose.

Figures: `results/summary.png` (headline), `results/stepB_openloop.png`, `results/stepA_offline.png`, `results/step0_consistency.png`.
