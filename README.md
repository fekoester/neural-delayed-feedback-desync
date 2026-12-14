# desync — differentiable delayed-feedback desynchronization

Simulators, baselines and data generators for project D (learned nonlinear
delayed feedback for desynchronizing oscillator populations).

## Layout

| Module | What it does |
| --- | --- |
| `desync/delay.py` | History buffer with Catmull–Rom fractional-delay readout. It is C¹ in τ, so ∂x(t−τ)/∂τ is continuous and exact to O(dt³). It has a differentiable (deque) mode and a fast ring-buffer mode; delays can be shared `(m,)` or set per batch element `(B,m)`. |
| `desync/systems.py` | Kuramoto, Ott–Antonsen (OA), Stuart–Landau, Bonhoeffer–van der Pol and Hindmarsh–Rose populations. Parameters can be set per batch element, so one batch can hold a whole parameter sweep. |
| `desync/controllers.py` | `Zero`, `Pyragas`, `LinearDelay` (includes Rosenblum–Pikovsky), `PHT` (analytic, quarter-period-delay and real modes), `NeuralDelay` (MLP with learnable delays, optional linear skip, zero at the origin, saturation), `OUExcitation` (open-loop system-ID input). |
| `desync/simulate.py` | Closed-loop stochastic Heun integrator with the control held constant over each step. It computes ⟨R²⟩, ⟨u²⟩ and ⟨X²⟩ losses, supports truncated BPTT with a per-segment callback, and does uncontrolled warm-up and history loading. |
| `desync/stability.py` | Chebyshev-collocation spectra of linear delay equations with Newton refinement, the OA linearization for real and complex feedback, stability charts, and linearization of any controller at the origin. |
| `desync/datasets.py` | Generators: `sync_bank`, `free_traces`, `sysid`, `baseline_sweep`, `oa_chart`. |
| `desync/presets.py` | Default parameter sets. |
| `scripts/make_data.py` | Generates everything (`--scale small` on CPU, `--scale full` on GPU). |
| `tests/` | Physics and gradient checks (`python -m pytest -q tests`). |

## Conventions (important for signs)

Control enters through a complex forcing field. A real u becomes
H_u = u e^{iβ}; a complex output S (for example PHT) is used as H_u = S.

- Kuramoto: φ̇_j = ω_j + Im[(K z + H_u) e^{−iφ_j}] + √(2D) ξ_j. With β = 0 this
  gives g(φ) = −sin φ, which is the phase reduction of adding u to ẋ in the
  Stuart–Landau model.
- OA: ż = (iω₀ − Δ) z + ½ (H − H̄ z²), H = K z + H_u. With noise D, Δ → Δ + D
  (circular-cumulant closure; exact for D = 0).
- OA linearization with u = a₀X(t) + Σ aᵢ X(t−τᵢ) and μ = K/2 − Δ:
  (λ−μ)² + ω₀² − ½(λ−μ)(a₀ + Σ aᵢ e^{−λτᵢ}) = 0.
  Only the controller's Jacobian at the origin enters this equation.

## Verified so far (tests)

- Delay readout and ∂/∂τ match analytic values to 1e-6 / 1e-4.
- Finite-N Kuramoto (N = 4000, Lorentzian quantiles) reaches the OA value R* = √(1 − 2Δ/K) to within 0.02.
- The Pyragas growth rate in the OA simulator matches the rightmost root of the characteristic equation to within 5e-3, for four (gain, τ) pairs that include stable and unstable cases.
- Autograd gradients with respect to the learnable delays match central finite differences.
- Splitting a rollout into truncated-BPTT segments gives the same loss as the full rollout.
- The quarter-period-delay PHT reconstruction reproduces the analytic-signal PHT.
- Data check: the OA Pyragas sweep from the synchronized state agrees with linear stability at 134 of 143 grid points. All 9 mismatches are marginally stable points (spectral abscissa between −0.007 and −0.02) that had not finished decaying within the simulated time.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/make_data.py --scale small            # CPU, ~10 min
python scripts/make_data.py --scale full --device cuda
```

Datasets are not committed (`data/` is gitignored); regenerate them with the script.
Literature: `docs/lit_novelty.md` (novelty check), `docs/baseline_models.md` (exact baseline equations and parameters).
