# runs/kur_n2000: neural delayed feedback on a finite Kuramoto population

Figure: `figs/fig5_summary_kur_n2000.png` (`scripts/plot_run_summary.py`).
Data: `export.json` (from `scripts/export_run.py --every 10`) and
`compare.json` (from `scripts/eval_compare.py`). Checkpoints stay on the
training machine.

## Setup
* Kuramoto, Lorentzian quantile frequencies: w0 = 1, Delta = 0.05,
  K = 0.2 = 2 K_c, N = 2000. Real control enters as H_u = u (beta = 0).
  Only X = R cos(Psi) is observed.
* Controller: NeuralDelay with m = 4 learnable delays, MLP 64-64 SiLU, linear
  skip, u_max = 2, u(0) = 0.
* Training:
  * objective <R^2> + 0.1 <u^2> over T = 100 episodes started from
    synchronized bank states;
  * TBPTT 250 steps, batch 32, Adam (lr 3e-3, delays 1e-2);
  * 600 iterations on the GPU with ROCm/HIP graphs, split into 5 resumed
    chunks.
* Bad gradients at iterations 115-125: a buffer-aliasing bug in the graphed
  gradient accumulation (fixed in 1111651) gave wrong gradients there. The
  run continued from that state.

## Results (eval: 64 bank states, T = 400, averages over t in [200, 400])

| controller | N<R^2> | N<u^2> | OA abscissa |
|---|---|---|---|
| neural (it 600) | 0.105 +- 0.001 | 0.335 | -0.369 |
| neural, linearized at R = 0 | 0.104 +- 0.001 | 0.334 | -0.369 |
| Pyragas k=1.5, tau=T0/2 | **0.095 +- 0.001** | **0.128** | -0.137 |
| Pyragas k=2, tau=T0/2 | 0.098 | 0.185 | -0.100 |
| Pyragas k=1, tau=T0/2 | 0.112 | 0.090 | -0.182 |
| Pyragas k=1, tau=1.5T0 | 0.124 | 0.096 | -0.017 |
| Pyragas k=0.5, tau=1.5T0 | 0.131 | 0.025 | -0.042 |
| Pyragas k>=1.5, tau=1.5T0 | 3.7 ... 196 (not settled) | | > -0.009 |

## Findings
* **Steady state.** Pyragas at tau = T0/2, k = 1.5, Pareto-dominates the
  network: R^2 is 10% lower with 2.6x less control power. On the training
  weighting J = N<R^2> + 0.1 N<u^2>, Pyragas scores 0.108 and the network
  0.138.
* **Transient.** The network's linearization decays 2.7x faster than that
  Pyragas point (-0.37 vs -0.137) and 1.6x faster than the fastest Pyragas
  tested (k=0.5, T0/2: -0.23). The training objective (T = 100 from
  synchrony) is dominated by the transient, which is what the network
  learned to win.
* **The network is its linearization in steady state:** 0.1047 vs 0.1038,
  within 1 s.e. At R ~ 0.006 the MLP's curvature and the tanh saturation are
  irrelevant. Nonlinearity can only matter in the transient (|u| up to 1.4
  in the first few time units).
* **Earlier comparison was not like for like.** The "best Pyragas
  N<R^2> = 0.073" came from the N = 10^4 sweep. On the same N = 2000 states
  that point gives 0.124. N<R^2> is therefore not N-invariant here, and
  comparisons must use the same population and states.
* **Linear-noise (H2) theory is not yet trustworthy.**
  `scripts/linear_noise_h2.py` treats finite-N fluctuations as random-phase
  noise. It is within 20% for the network but 2-5x too high for Pyragas, and
  it ranks the two wrongly. Likely cause: with quantile frequencies and
  synchronized initial states the finite-N drive is not random-phase noise.

## Next
1. Train with a steady-state objective: t_skip >= 100 or long T, with an
   initial state near R ~ 0. Sweep lambda for a Pareto front on the same
   states and compare with the Pyragas front (tau, k) at equal N.
2. A two-phase objective (transient + steady) to see if one controller can
   win both.
3. Fix or replace the H2 theory: drive it with the empirical spectrum of the
   finite-N fluctuations instead of the Lorentzian.
