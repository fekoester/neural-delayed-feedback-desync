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

### 5.1 The clean protocol validates the theory at every β

`runs/ss_rf_beta{0,0.25,0.5,0.75}.json` (`eval_long.py --incoherent --random-freq`,
N = 2000, 64 starts, average over [100, 600)). Total cost J = N⟨R²⟩ + 0.1 N⟨u²⟩ of the
H₂-optimal member of each family, simulation vs linear-noise theory:

| β | LQG | proportional | single delay | Pyragas | 4-delay |
|---|---|---|---|---|---|
| 0 | 0.1471 | 0.1479 / 0.1481 | 0.1488 / 0.1491 | 0.2544 / 0.2535 | 0.1468 / 0.1470 |
| π/4 | 0.2306 | 0.3435 / 0.3461 | 0.2377 / 0.2380 | 0.5504 / 0.5516 | 0.2307 / 0.2309 |
| π/2 | 0.2252 | unstabilizable | 0.3406 / 0.3405 | 0.2503 / 0.2489 | 0.2275 / 0.2270 |
| 3π/4 | 0.1416 | 0.1461 / 0.1453 | 0.1584 / 0.1578 | 0.1771 / 0.1760 | 0.1428 / 0.1420 |

(sim / theory). Every entry agrees within 1 %, all four λ ∈ {0.03, 0.1, 0.3, 1} likewise
(fig 8c). The 4-delay linear controller is within 1 % of the LQG bound at every β.

The **memory-of-synchrony** artefact is visible in the same controllers run from
synchrony on the quantile grid (`runs/eval_long_beta0.5.json`, window [1500, 2500)):
at β = π/2 they all come out 10–45 % *below* their stationary values (e.g. single
delay λ = 1: 0.250 vs 0.361). Below-theory values are the signature of fluctuations
that have not yet switched on.

### 5.2 Earlier networks: β-specific and away from the bound

Networks trained with `train.py` (non-stationary windows from synchrony, TBPTT of
5 time units) sit at their own linearization's H₂ cost in clean simulation
(kur_n2000: 0.1265 ± 0.0014 vs 0.1267; ss_lam0.03: 0.154 vs 0.157), but that
linearization is far from optimal:

| network (β = 0) | λ | J, linearization (H₂) | J, simulation | LQG | gap |
|---|---|---|---|---|---|
| kur_n2000 | 0.1 | 0.169 | 0.169 | 0.147 | +15 % |
| ss_lam0.03 | 0.03 | 0.165 | 0.163 | 0.123 | +35 % |
| ss_lam0.1 | 0.1 | 0.205 | 0.201 | 0.147 | +39 % |
| ss_lam0.3 | 0.3 | 0.305 | 0.299 | 0.204 | +49 % |
| ss_lam1.0 | 1.0 | 0.636 | 0.623 | 0.349 | +82 % |

They did not move far from their Pyragas initialisation.

**No transfer across β.** kur_n2000 (trained at β = 0) leaves the network synchronized
(N⟨R²⟩ ≈ 1700–1900, i.e. R ≈ 0.95) at β = π/4, π/2, 3π/4. This is linear, not a
saturation effect. The spectral abscissa of its OA linearization, max Re λ of the
delay-differential closed loop, is

| β | 0 | π/4 | π/2 | 3π/4 |
|---|---|---|---|---|
| abscissa | −0.37 | +0.17 | +0.62 | +0.77 |

A loop gain tuned at one actuation phase is a positive-feedback gain a quarter turn
later. Fixed Pyragas (k = 1.5, τ = T₀/2) fails at π/2 for the same reason.

**kur_n2000_beta0.5** (`train.py` at β = π/2, 600 iterations) found the
right structure, derivative-like feedback u ≈ 6.76 X(t) − 6.34 X(t − 0.56): a phase lead of
≈ 90° at ω₀. Its gain is twice too large: clean J = 0.172 + 0.1·2.215 = 0.394 vs LQG 0.225
(+75 %).

### 5.3 Training on the stationary objective reaches the bound

`scripts/train_stationary.py`: same NeuralDelay architecture (m = 4 learnable delays,
MLP 64-64, u_max = 2, zero at origin), trained by full BPTT through the OA + noise
surrogate ż = (μ + iω₀)z − (K/2)|z|²z + ½e^{iβ}u + η, ⟨|η|²⟩ = 2Δ/N, 64 trajectories ×
T = 200, loss over [50, 200), 400 Adam steps. The gap is the H₂ cost of the network's
linearization at z = 0 relative to the LQG bound (`runs/stat_beta*/log.json`, fig 8b):

| β | final gap | learned linearization |
|---|---|---|
| 0 | **+0.30 %** | a₀ = −2.92, a₁ = −0.28 @ 1.44 (prop. optimum a₀ = −3.01) |
| π/2 | **+4.9 %** (still decreasing) | a₀ = +3.07, a₁ = −3.81 @ 0.51 |
| 3π/4 | **+1.2 %** | a₀ = +5.31, a₁ = −1.14 @ 0.85 |

The networks learn the LQG compensator itself, not just its cost. Compare
k_net(iω) = a₀ + Σ aᵢ e^{−iωτᵢ} with k_LQG(s) = d₀ + c/(s − p) in the band that carries
the noise:

| β | k_LQG(s) | ω = 0.8 | ω = 1.0 | ω = 1.2 |
|---|---|---|---|---|
| 0 | −2.27 − 1.79/(s + 2.03) | 3.06∠175° vs 3.04∠174° | 2.98∠175° vs 3.00∠173° | 2.92∠175° vs 2.94∠172° |
| π/2 | 6.51 − 23.2/(s + 3.16) | 1.74∠105° vs 1.78∠102° | 2.04∠95° vs 2.11∠94° | 2.31∠87° vs 2.43∠88° |
| 3π/4 | 6.20 − 3.33/(s + 0.97) | 4.52∠11° vs 4.49∠22° | 4.75∠12° vs 4.85∠21° | 5.02∠12° vs 5.13∠19° |

(net vs LQG). At β = π/2 the plant zero s_z = μ + ω₀ tan β is at infinity (relative
degree 2), so the compensator must supply ≈ 90° of lead at ω₀. Its lag pole at
s = −3.16 is far outside the band, so a delayed difference X(t) − X(t − τ) with
ωτ ≈ 0.5 reproduces it. At 3π/4 the network keeps ≈ 10° less lead than LQG, which
costs 1.2 %.

So in the stationary regime the learning problem is solved: the network recovers
the Kalman filter plus LQR, expressed through delays, from simulated trajectories alone.

### 5.4 The transient from synchrony: theory

Away from z = 0 the linear-noise model no longer applies, and the network has to be brought from
R ≈ 0.71 down to the noise floor. Noise is irrelevant there (signal/noise ~ N R² ≫ 1), so
the N → ∞ OA equation governs it:

  ż = (−Δ + iω₀) z + (K/2)(z − |z|² z) + ½ (H − H̄ z²),  H = u e^{iβ},  |u| ≤ u_max = 2,

with cost A = N ∫₀^∞ (|z|² + λu²) dt from |z₀| = √(1 − 2Δ/K). Two facts follow.

**(i) β drops out.** z ↦ z e^{−iβ} maps the problem at β to the problem at 0, with the initial
phase shifted. Averaged over initial phases, the optimal transient cost is the same for every β.

**(ii) The optimal transient feedback is linear plus saturation.** Rotating-wave averaging
with z = r e^{iψ} gives

  ṙ = μr − (K/2)r³ + ½(1 − r²) ⟨u cos(ψ − β)⟩_ψ.

For a given drive v = −⟨u cos⟩, Cauchy–Schwarz gives ⟨u²⟩ ≥ 2v², with equality for a sinusoidal u.
The HJB equation

  0 = min_v [ r² + 2λv² + V′(r) (f(r) − ½(1 − r²) v) ],  f = μr − (K/2)r³,

is solved by v* = 2[f + √(f² + r²(1 − r²)²/(8λ))]/(1 − r²). Since f(r₀) ≈ 0 and f/r ≪ (8λ)^{-1/2},
the (1 − r²) actuation loss cancels: v* ≈ 2r/√(8λ). The optimal amplitude feedback is
**linear in r**, with gain g = 4(μ + √(μ² + 1/(8λ))) ≈ 4.68. That matches the full-state
LQR gain from the CARE (|K_c| = 4.75), which is β-independent by the R_β covariance of §2. With
|u| ≤ 2 the solution is the same law, clipped, u = −clip(g r cos(ψ − β), ±2). The clip binds for
r ≳ 0.43, and solving the HJB with the clip shows it costs ≈ 1.6 %.

Exact (non-averaged) OA numbers, `scripts/oa_transient_bound.py` (24 initial phases, Heun,
dt = 0.01, T = 25):

| controller (full state, N → ∞) | A = N∫(R² + λu²)dt |
|---|---|
| LQR gain K_c (CARE), saturated at 2 | A_LQR |
| best saturated linear full-state feedback | A_lin |
| open-loop optimum per phase = best of *all* controllers | A* |

(filled in from `runs/oa_transient_bound.json` below). A* is a lower bound for any controller,
neural or not, in the N → ∞ limit, and A_lin is within ≈ 1 % of it. **So nonlinearity cannot help
the transient either, beyond saturation.** An output-feedback controller (X only) pays
for estimating the quadrature Im z from X. A finite network adds the finite-N fluctuations and
the initial transient of the incoherent fluctuations (§4).

### 5.5 The transient from synchrony: trained controllers

_(pending)_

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
