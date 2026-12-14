# Steady-state desynchronization is an LQG problem

Kuramoto network, N = 2000, Lorentzian frequencies (ω₀ = 1, Δ = 0.05), K = 0.2 = 2K_c,
mean-field measurement X = Re z, actuation θ̇_j ∋ Im[u e^{iβ} e^{-iθ_j}], cost
J = N⟨R²⟩ + λ N⟨u²⟩ (time average in steady state).

**Summary.**
1. Once the controller has desynchronized the network, everything that is left is
   O(N^{-1/2}) finite-size fluctuation around z = 0, and the closed loop is
   *exactly* (to second order) a linear system driven by white noise.
2. The optimal causal controller observing X is therefore linear (separation
   principle): a 1-D Kalman filter plus an LQR gain. Its cost has a closed form.
   No neural / nonlinear / delayed controller can beat it in steady state.
3. Linear delayed feedback with 4 delays reaches this bound to within 1 % for
   every actuation phase β and λ tested. Proportional feedback u = a₀X reaches it
   only near β ≈ 0 and β ≈ 3π/4; at β = π/2 it cannot even stabilize.
4. The theory matches simulation to 1 % for random (i.i.d.) frequency samples.
   Two artefacts made earlier "steady-state" numbers misleading:
   the memory of synchrony, and the regular quantile frequency grid.

---

## 1. Linear-noise model (exact second-order statistics)

Write z = N⁻¹Σ e^{iθ_j}. Linearizing about the incoherent state, the response of
the population to any forcing H(t) is, for Lorentzian g, exactly that of the OA pole
iω₀ − Δ. The finite-N part z_free(t) = N⁻¹Σ e^{i(ω_j t + θ_j⁰)} with random phases has
spectrum (2π/N) g(ω) = (2Δ/N) / ((ω−ω₀)² + Δ²) = (2Δ/N)|iω − iω₀ + Δ|⁻². That is
white noise of intensity 2Δ/N filtered by the same pole. Hence

    ż = (iω₀ + μ) z + ½ e^{iβ} u + η,     μ = K/2 − Δ = 0.05,     ⟨η(t) η*(t')⟩ = (2Δ/N) δ(t−t').

Checks: K = 0 gives N⟨R²⟩ = 1. For K < K_c it gives N⟨R²⟩ = 1/(1 − K/K_c), the
classical finite-size result.

In real coordinates v = (Re z, Im z), with N-scaled noise:

    dv = (A v + B u) dt + √Δ dW,   A = μ I + ω₀ J = [[μ, −ω₀],[ω₀, μ]],   B = ½ (cos β, sin β)ᵀ,   X = e₁ᵀ v.

For linear delayed feedback u = k * X with k(ω) = a₀ + Σᵢ aᵢ e^{−iωτᵢ}:

    N⟨R²⟩ = Δ ∫ dω/2π ‖G(iω)‖²_F,   N⟨u²⟩ = Δ ∫ dω/2π |k(ω)|² ‖e₁ᵀ G(iω)‖²,
    G = (iω − A − B k(ω) e₁ᵀ)⁻¹.

The integral is finite even for unstable loops, so stability is imposed separately
via the spectral abscissa of the OA delay equation. Code: `scripts/h2_opt.py`.

## 2. The LQG bound

The system is linear and Gaussian and the cost is quadratic, so the optimum over
**all** causal controllers u(t) = F[X(s ≤ t)] is linear (separation principle).
This includes nonlinear, neural and delayed controllers.

**Full-state part.** Solve the Riccati equation (CARE)

    Aᵀ P + P A − P B Bᵀ P / λ + I = 0,    K = Bᵀ P / λ,    J_full = Δ tr P.

**Rotation covariance.** Let R_φ be the rotation by φ. It commutes with A, and
B(β) = R_β B(0). Hence P(β) = R_β P(0) R_βᵀ and K(β) = K(0) R_βᵀ.
- J_full does not depend on β.
- The optimal full-state gain rotates rigidly with the actuation phase.

**Filter.** The measurement is noiseless, so v₁ = X is known exactly and only v₂ is
estimated. The innovation is dv₁ − (μ v₁ + b₁ u) dt = −ω₀ v₂ dt + √Δ dW₁. This is a
1-D Kalman–Bucy problem:

    0 = 2μ s + Δ − ω₀² s² / Δ   ⇒   s = Δ (μ + √(μ² + ω₀²)) / ω₀² = 0.0526,
    filter pole at −√(μ² + ω₀²) (independent of β and λ).

**Closed form.**

    J_LQG(β, λ) = Δ tr P + λ s K₂(β)²  =  J_full(λ) + λ s |K|² sin²(β − β*).

β* is the actuation phase at which the optimal full-state gain is parallel to e₁. At
β*, the LQR only needs the measured quadrature, so partial observation costs
nothing. At β* ± π/2 it needs exactly the unobserved quadrature and pays
λ s |K|². The formula matches the numerical CARE solution to 10⁻¹⁵.

The optimal compensator is first order:

    u = k(s) X,   k(s) = d₀ + c / (s − p)

Example: at β = 0, λ = 0.1, k(s) = −2.27 − 1.79/(s + 2.03). Evaluating this k on the
H2 frequency grid reproduces J_LQG to 10⁻³. Code: `scripts/lqg_bound.py` →
`runs/lqg_bound.json`.

| λ | J_full | λ s \|K\|² | β* | J_LQG at β = 0 | worst β | J_LQG worst |
|---|---|---|---|---|---|---|
| 0.03 | 0.0910 | 0.1147 | 0.824π | 0.1226 | 0.32π | 0.2056 |
| 0.1 | 0.1269 | 0.1185 | 0.865π | 0.1471 | 0.36π | 0.2453 |
| 0.3 | 0.1930 | 0.1254 | 0.903π | 0.2042 | 0.40π | 0.3184 |
| 1.0 | 0.3440 | 0.1413 | 0.938π | 0.3493 | 0.44π | 0.4853 |

As λ → ∞ (weak control), β* → π, i.e. "push along the measured quadrature". Cheaper
control makes the optimal gain lead by an increasing angle, because the oscillation
rotates during the response.

## 3. What delays buy: optimal cost per controller family

Each family was optimized on the H2 integral with an OA stability margin of 0.02
(`runs/h2_beta.json`). The table shows J at λ = 0.1.

| β | proportional a₀X | single delay aX(t−τ) | Pyragas k[X(t−τ)−X] | 4-delay linear | **LQG bound** |
|---|---|---|---|---|---|
| 0 | 0.1481 | 0.1491 | 0.2535 | 0.1470 | **0.1471** |
| π/4 | 0.3461 | 0.2380 | 0.5516 | 0.2309 | **0.2306** |
| π/2 | not stabilizable | 0.3405 | 0.2489 | 0.2270 | **0.2252** |
| 3π/4 | 0.1453 | 0.1578 | 0.1760 | 0.1420 | **0.1416** |

(The 4-delay value at β = 0 sits at the bound within the ~10⁻⁴ grid error.)

Why proportional feedback fails at some β: the plant X/u has the transfer function

    P(s) = ((s − μ) cos β − ω₀ sin β) / (2[(s − μ)² + ω₀²]).

Its zero is s_z = μ + ω₀ tan β.
- β = π/2: there is no finite zero (relative degree 2). Proportional feedback only
  shifts the frequency, so the loop cannot be damped; derivative action (≈ short-delay
  Pyragas) is needed.
- β = π/4: s_z = +1.05, a fast right-half-plane zero.
- β = 3π/4: s_z = −0.95, minimum phase. High-gain proportional feedback is then
  nearly optimal: as a₀ → ∞, N⟨R²⟩ → Δ/(ω₀ − μ) ≈ 0.053.

Delays approximate the first-order LQG compensator. Delay feedback therefore matters
exactly when β is away from the "proportional-friendly" phases. Pyragas
difference feedback is a poor parameterization except near β ≈ π/2, where it acts as
a derivative.

## 4. Simulation checks (finite N)

`scripts/noise_check.py`: N = 2000, 64 incoherent random-phase starts, average over
t ∈ [100, 600), β = 0.

| Controller | Theory N⟨R²⟩ | Random frequencies | Quantile grid |
|---|---|---|---|
| u = −4X | 0.1109 | 0.1100 ± 0.0017 | 0.1181 ± 0.0008 |
| u = −X | 0.2659 | 0.2686 ± 0.0035 | 0.2731 ± 0.0032 |
| Pyragas k = 1.75, τ = T₀/4 | 0.4404 | 0.4355 ± 0.0086 | 0.4533 ± 0.0090 |
| Pyragas k = 1.5, τ = T₀/2 | 0.2174 | 0.2187 ± 0.0035 | 0.2408 ± 0.0025 |

With i.i.d. random frequencies the theory is exact (ratios 1.00 ± 0.01). The regular
quantile grid, used for training, gives a systematic +3–11 % excess that creeps up
slowly. Regularly spaced frequencies are known to have atypical finite-N behaviour
(Pazó 2005; Ottino-Löffler & Strogatz 2016).

**Memory of synchrony.** Starting the controller from the synchronized state is a
separate problem. Then θ_j(0) is a smooth function of ω_j, and with a quantile grid
z_free(t) is a quasi-Monte-Carlo sum. Its fluctuations only become random once
t · δω ≳ 1, where δω = 1/(N g(ω)) is the local spacing; near ω₀ that is
t ~ 1/δω = N/(πΔ) ≈ 1.3·10⁴. Fluctuations therefore switch on from the tails inwards, and
windows like t ∈ [200, 400] (or even [1500, 2500)) are not stationary. Earlier
statements such as "Pyragas beats the network in steady state" were artefacts of this.

**Clean protocol.** Incoherent random-phase starts, i.i.d. Lorentzian frequencies,
T = 600, average over [100, 600): `eval_long.py --incoherent --random-freq`.

## 5. Trained networks against the bound

_(filled in from runs/ss_rf_beta*.json)_

## 6. Consequences for the project

- In the steady-state regime the learning problem has a known answer. The neural
  controller's job there is at most to *find* the LQG compensator from data, which
  matters when β, Δ, ω₀ are unknown. It cannot beat linear theory.
- Where neural / nonlinear control can matter is the **transient**: getting from
  R ≈ 0.7 to the noise floor (nonlinear, large signal). Also robustness to unknown or
  drifting β. These are the benchmarks to report, with the LQG floor as the
  asymptote.
- β is physically the phase between the recorded quadrature and the effective
  stimulation quadrature (phase-response-curve phase relative to the LFP). It is
  unknown in practice, and §2 shows the attainable floor varies by ×2 with β.
  Adapting the delays/filter to β is the natural job for learning.
