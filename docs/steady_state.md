# Desynchronization by delayed feedback: an LQG floor and a transient bound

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
5. A neural delayed-feedback controller trained on the stationary objective learns the LQG
   compensator: +0.3 % (β = 0), +1.2 % (3π/4), +4.9 % (π/2, still improving) above the bound.
   Its k(iω) matches k_LQG(iω) in the noise band (§5.3).
6. The transient from synchrony has its own N → ∞ bound, A* = 1619 for every β, and in the full-state
   problem the optimal feedback is linear plus saturation, within 1.1 % (§5.4). Trained on the
   transient, the network comes within 1.2–7.5 % of A*. It beats the best transient-trained
   linear delayed feedback by 0.9–4.1 % (stable under longer linear training) and the steady-state-optimal controllers by 2–27 %. It
   also stays within 1–8 % of the LQG floor (§5.5).
7. Mechanism: the network's describing function rotates with amplitude from the LQG compensator
   onto the full-state transient optimum (§5.6). A 21-parameter distillation, two 4-delay linear
   laws switched once by an amplitude estimate, comes within 0.6–0.8 % of the network on the
   transient and matches its floor (§5.7). The switch is a short "kick" at the start of the
   transient, then a single linear law.
8. Unknown β (§5.8). No fixed delayed-feedback law stabilizes the incoherent state for β anywhere
   in an interval wider than ≈ 1.2π (first-order theory: π). Over the full circle the best fixed
   law is no better than open loop. An adaptive GRU trained on β ~ U[0, 2π) desynchronizes at every
   β, but at a cost 3–5.5× the per-β optimum on the transient and 1.6–17× the LQG floor. At the floor it
   does not track β continuously. It identifies the sign of the actuation (1 bit) and switches
   between two robust laws, k ≈ 1.2∠74° and ≈ 0.95∠−89°.
9. A designed adaptive controller (§5.9) closes that gap. It uses a bank of 32 EKFs on the OA model,
   one per β hypothesis, with Bayesian weights and certainty-equivalence control u = κ(ẑ e^{−iβ̂}).
   With β unknown it reaches J_T 5.9–6.6 against 5.4–6.0 for the oracle (A within 4–19 %,
   typically 8 %), and its floor is 1.1–1.4× LQG. Identification from synchrony takes ≈ 0.1 time
   units, because the Fisher information N u²/4Δ is ~10⁴ per time unit there. The GRU's 3–5.5× gap is
   a learning failure, not the price of adaptation.
10. Model uncertainty (§5.10). Mis-specified Δ or K costs the designed controller ≤ 1 %; a wrong ω₀
   costs up to 21 %, because the β bank absorbs the frequency error into a biased β̂. A joint
   (β, ω₀) bank removes that (≤ 4 %, ω̂₀ exact). It mis-attributes mismatches it does not model,
   such as Δ or a Gaussian g, to a spurious ω̂₀. The weak spot of the model-based approach is
   structural mismatch: for a Gaussian g, β identification costs it ≈ 25 %. That is the regime
   left for a learned adaptive controller.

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
| LQR gain K_c = (4.32, 1.96) (CARE), saturated as 2 tanh(u/2) | 1688 (+4.3 %) |
| best saturated linear full-state feedback, k = (5.22, 3.82) | 1637 (+1.1 %) |
| open-loop optimum per phase = best of *all* controllers | **1619** |

(`runs/oa_transient_bound.json`). A* is a lower bound for any controller,
neural or not, in the N → ∞ limit, and the best saturated linear law is within 1.1 % of it. **So nonlinearity cannot help
the transient either, beyond saturation.** An output-feedback controller (X only) pays
for estimating the quadrature Im z from X. A finite network adds the finite-N fluctuations and
the initial transient of the incoherent fluctuations (§4).

### 5.5 The transient from synchrony: trained controllers

`scripts/eval_transient.py`: N = 2000 Kuramoto, i.i.d. Lorentzian frequencies, the same 32
synchronized starts (R = 0.709) for every controller, T = 300, sampling every 0.1. Metric:
the transient area A = ∫₀^T (ℓ(t) − ℓ_floor) dt, with ℓ = N R² + 0.1 N u² and ℓ_floor the
mean over [200, 300). All controllers face the same starts, so differences are given with
**paired** standard errors. Results are in `runs/transient2_{e,l}_beta*.json` and fig 9.

Controllers:
- **neural, transient**: `train_stationary.py --init sync --t-skip 0 --T 200`. Same architecture as
  §5.3, but trained from synchrony, so the loss contains the whole transient. Two seeds.
- **linear + tanh, transient**: the same pipeline with `--hidden 0`, i.e.
  u = 2 tanh((a₀X + Σ aᵢX(t − τᵢ))/2) with 4 learnable delays. Started cold (gains
  ~ N(0, 0.05)) or from the H₂-optimal 4-delay controller (`--init-h2`).
- **neural, stationary**: the §5.3 networks (≈ the LQG compensator).
- **H₂-optimal linear** families of §3 (unsaturated).

| | β = 0 | β = π/2 | β = 3π/4 |
|---|---|---|---|
| bound A* (N → ∞, full state, any controller) | 1619 | 1619 | 1619 |
| **neural, transient** (seed 0 / seed 1) | **1638 / 1638** (+1.2 %) | **1685 / 1679** (+4.1 %) | **1740 / 1742** (+7.5 %) |
| linear + tanh, transient, from H₂ opt., 400 it | 1711 (+4.5 ± 0.8 %) | 1748 (+3.8 ± 0.5 %) | 1759 (+1.1 ± 0.2 %) |
| linear + tanh, transient, from H₂ opt., 600 it, 3× lr | 1705 (+4.1 ± 0.8 %) | 1743 (+3.5 ± 0.5 %) | 1756 (+0.9 ± 0.2 %) |
| linear + tanh, transient, cold start | 1914 (+16.9 ± 1.1 %) | 1779 (+5.6 ± 0.5 %) | 1771 (+1.8 ± 0.3 %) |
| kur_n2000 / kur_n2000_beta0.5 (`train.py`) | 1714 (+4.7 ± 0.6 %) | 1748 (+3.7 ± 0.3 %) | — |
| H₂-optimal 4-delay linear | 1954 (+19 ± 2 %) | 2079 (+23 ± 3 %) | 1781 (+2.4 ± 0.6 %) |
| neural, stationary objective | 1966 (+20 ± 2 %) | 2140 (+27 ± 3 %) | 1801 (+3.5 ± 0.2 %) |
| H₂-optimal proportional | 2109 (+29 ± 3 %) | unstabilizable | 1828 (+5.0 ± 0.6 %) |
| H₂-optimal Pyragas | 3683 (+125 %) | 2074 (+23 %) | 2939 (+69 %) |

In the first row, percentages are relative to A*. Elsewhere they are the paired difference to the
neural transient controller (seed 0). Time to N⟨R²⟩ < 10 (R < 0.07): 2.7–2.9 for the
transient-trained controllers, 4.2–4.8 for the steady-state-optimal ones.

What this shows:

1. **The objective matters more than the architecture.** The network trained on the stationary
   objective is, by §5.3, the LQG compensator, and it is as slow from synchrony as the H₂-optimal
   linear controller (+20–27 % at β = 0, π/2). The LQG compensator is tuned to small noisy
   signals: its filter discards the high-SNR information available early in the transient.
2. **Trained on the transient, the network gets within 1.2–7.5 % of A*.** A* is an N → ∞,
   full-state bound over all controllers, so this includes the cost of seeing only X and of
   finite N. The two seeds agree to 0.0 / 0.3 / 0.1 %. The optimum is well defined and
   reproducible.
3. **Neural beats the best linear delayed feedback we found by 4.1 / 3.5 / 0.9 %, and the
   gap survives longer training.** That linear controller is saturated, has 4 learned delays,
   and was trained on the same objective from the H₂ optimum. Continuing it from 400 to 600
   iterations at 3× the learning rate (`runs/linh2L_beta*`, evaluated in
   `runs/transient3_e_beta*.json` on the same 32 starts) improved A by only
   −0.33 ± 0.05 / −0.31 ± 0.07 / −0.20 ± 0.03 % (better on 28 / 23 / 29 of 32 starts). The
   neural advantage shrank from 4.5 / 3.8 / 1.1 % to 4.1 / 3.5 / 0.9 %, still 5.4 / 7.0 / 5.7
   paired s.e. Even at a constant rate, another 1000 iterations would gain ≈ 1.6 %. That is less
   than the gap at β = 0 and π/2, though it could close the 0.9 % at 3π/4. The gap is real at
   two of three β, but small. A cold-started linear controller ended 17 % worse at β = 0, so the
   linear landscape also has bad local optima.

   Where does the edge come from? In the full-state N → ∞ problem nonlinearity is worth only
   1.1 % (A_lin vs A*, §5.4), yet the X-only linear controller sits 5.3 % above A* at β = 0.
   With more transient training the linear floor also got *worse* (ℓ_floor 0.190 → 0.201,
   0.315 → 0.331, 0.148 → 0.155; 37 / 47 / 10 % above J_LQG, the neural floor 7 / 6 / 3 %). That
   suggested a compromise between the transient and the floor. §5.6 tests this: the floor part is
   real, but it is *not* what costs the linear law its transient. The edge on A comes from a
   continuous phase schedule inside the transient.
4. **One controller does both jobs.** The transient-trained networks also hold the noise floor:
   their linearizations are within 3.0 / 7.8 / 1.3 % of the LQG bound (fig 8b, dashed). Their
   simulated floors are ℓ_floor = 0.158 / 0.240 / 0.146 vs J_LQG = 0.147 / 0.225 / 0.142.
5. **β matters for output feedback, not for the bound.** A* is β-independent (§5.4 (i)), yet the
   attained transient cost rises from +1.2 % (β = 0) to +7.5 % (β = 3π/4). This is the transient
   counterpart of the β-dependence of J_LQG − J_full in §2: what varies with β is how well
   the controller can infer the state from X.

### 5.6 Mechanism: what the network does that a linear law cannot

**Describing function.** `scripts/describing_function.py` drives a controller with
X = a cos ωt, each delay tap seeing a cos ω(t − τᵢ), and takes the first harmonic,
N(a, ω) = (2/aT)∫₀ᵀ u e^{−iωt} dt. For a linear law N = k(iω) for every a, and saturation only
shrinks |N|. Two theory references at ω₀:

- **small signals:** the LQG compensator k_LQG(iω₀) (§2);
- **large signals:** the full-state transient optimum of §5.4, u = −(K₁ Re z′ + K₂ Im z′) with
  z′ = z e^{−iβ} and K = (5.22, 3.82). For a sinusoid, Im z′ is X delayed by a quarter period, so
  N_tr = (−K₁ + iK₂) e^{−iβ}, i.e. |N_tr| = 6.47 at phase 143.8° − β.

| β | net, a ≤ 0.05 | k_LQG(iω₀) | net, a = 1 | N_tr (theory) | trained linear (all a) |
|---|---|---|---|---|---|
| 0 | 2.77 ∠ 167° | 3.00 ∠ 173° | 2.37 ∠ 144° | ∠ 144° | 2.56 ∠ 155° |
| π/2 | 1.87 ∠ 98° | 2.11 ∠ 94° | 2.46 ∠ 43° | ∠ 54° | 3.64 ∠ 70° |
| 3π/4 | 5.17 ∠ 12° | 4.85 ∠ 21° | 2.41 ∠ 7° | ∠ 9° | 7.08 ∠ 9° |

(fig 10, `runs/mechanism_e.json`, `runs/describing_local_beta*.json`; the second seed agrees:
165° → 146°, 95° → 44°, 10° → 5°.)

**The transient-trained network is a continuous amplitude schedule between the two optimal
laws.**
- For R ≲ 0.1 it is ≈ the LQG compensator.
- Toward the sync amplitude its phase rotates onto the full-state transient optimum (exact at
  β = 0 and 3π/4, 11° off at π/2). The rotation is −23°, −55° and −5° across a ∈ [0.1, 1].
- The best linear law has to pick one phase for all a. It picks one in between (155° between
  173° and 144°, 70° between 94° and 54°). At 3π/4 the two endpoints are 12° apart and it
  takes the transient one.
- The phase spread φ_LQG − φ_tr = 30°, 40°, 12° matches the ordering of where the neural edge
  is small (3π/4: 0.9 %), though not 0 vs π/2 (4.1 % vs 3.5 %).

**Switched-controller test** (`eval_transient.py --switched`, same 32 starts). The H₂-optimal
4-delay law replaces each controller below an amplitude estimate
Â = √(X² + X(t − T₀/4)²) ≈ θ (logistic in ln Â, width 0.5).

| β | linear | linear → H₂ (θ = 0.03 / 0.1) | neural | neural → H₂ (θ = 0.03 / 0.1) |
|---|---|---|---|---|
| 0: A | 1705 | 1705 / 1703 | 1638 | 1637 / 1637 |
| 0: ℓ_floor | 0.201 | 0.154 / 0.154 | 0.158 | 0.153 / 0.153 |
| π/2: A | 1743 | 1742 / 1742 | 1685 | 1684 / 1685 |
| π/2: ℓ_floor | 0.331 | 0.227 / 0.225 | 0.240 | 0.225 / 0.225 |
| 3π/4: A | 1756 | 1756 / 1756 | 1740 | 1740 / 1741 |
| 3π/4: ℓ_floor | 0.155 | 0.143 / 0.143 | 0.146 | 0.143 / 0.143 |

- **A switch at the floor fixes the linear controller's floor completely, but not its
  transient.** Its A moves by ≤ 0.15 %. The neural controller's floor improves by the remaining
  2–6 % to the H₂ value, and its A is unchanged. So the floor/transient compromise is real but
  decoupled from A.
- **The 0.9–4.1 % neural edge sits entirely in the transient, R ≈ 0.05–0.7.** There the
  network's phase rotates continuously. (A_early over t < 5 carries all of A in every case.)

**A two-tap realization is not enough.** I tried
u = Re N(Â)·X − Im N(Â)·X_q, with the network's measured N(a, ω₀) or the theory interpolation
k_LQG → N_tr, and quadrature X_q = [X(t−d) − cos(ω₀d)X]/sin(ω₀d). Quick test, N = 500, 4 starts,
β = 0 (reference: network A = 350):
- **network's measured schedule:** A = 419–443 for d = 0.2–0.4, and 434 with d = T₀/4;
- **theory schedule:** A = 507 with d = T₀/4, and unstable at the floor for short d.

During the transient R decays at σ ≈ 0.5–1, comparable to ω₀, so the input is far from a
sinusoid. The network's response at the complex frequency s = −σ + iω₀ matters and is not fixed by
N(a, ω₀). (Probing N at complex s with a frozen envelope is ill-posed for the networks: their
taps reach 2T₀ and the probe inflates them by e^{στ} ~ 10⁵.) The describing function identifies
*what* the network schedules, but an interpretable surrogate has to schedule the whole delay
filter, not one complex gain. The natural candidate is u = sat(Σᵢ aᵢ(Â) X(t − τᵢ)): two 4-delay
laws blended by a learnable logistic in ln Â. That is ~12 parameters, trained end to end.

### 5.7 An interpretable controller: two linear laws switched by amplitude

`controllers.BlendedLinear` (21 parameters, all learned):

  u = 2 tanh([w L_big + (1 − w) L_small]/2),  L = a₀X + Σᵢ₌₁⁴ aᵢ X(t − τᵢ),
  w = σ((ln Â − ln θ)/s),  Â² = X² + X_q²,  X_q = [X(t − d) − cos(ω₀d) X]/sin(ω₀d).

It is trained like the others (`train_stationary.py --blend`, from synchrony, T = 200, 500 iterations,
lr 3·10⁻²). L_big starts from the trained linear law (`linh2L`), L_small from the H₂ optimum.
Evaluation uses the same 32 starts (`runs/blend_results.json`):

| | β = 0 | β = π/2 | β = 3π/4 |
|---|---|---|---|
| A: neural / **blend** / linear | 1638 / **1651** / 1705 | 1685 / **1695** / 1743 | 1740 / **1751** / 1756 |
| blend vs neural (paired) | +0.83 ± 0.16 % | +0.60 ± 0.15 % | +0.63 ± 0.11 % |
| linear vs neural (paired) | +4.14 ± 0.76 % | +3.45 ± 0.49 % | +0.91 ± 0.16 % |
| share of the linear–neural gap closed | 80 % | 83 % | 30 % |
| ℓ_floor: neural / **blend** / linear | 0.158 / **0.157** / 0.201 | 0.240 / **0.233** / 0.331 | 0.146 / **0.143** / 0.155 |
| learned θ, s, d | 0.56, 0.014, 0.12 | 0.67, 0.095, 1.34 | 0.036, 0.21, 0.47 |

- **Two linear laws and a switch reproduce the network to < 1 % on the transient, and match or beat
  it on the floor, at every β.** At β = 0 and π/2 the blend's describing function lies on top
  of the network's (fig 10, purple). The small-amplitude law moved from the H₂ optimum onto
  the network's own small-signal response (2.68∠167° vs 2.77∠167° at β = 0). The large-amplitude
  law at a = 1 is 2.37∠143° and 2.46∠48°, against the network's 2.37∠144° and 2.46∠43° and the
  full-state optimum's ∠144° and ∠54°.
- **The learned schedule is a hard switch, very early.** At β = 0 the switch sits at Â = 0.56
  with width s = 0.014 (a step). At π/2 it is Â = 0.67 with s = 0.1. The sync state has R = 0.71,
  so L_big acts only while R falls from 0.71 to ≈ 0.6, i.e. t ≲ 1.0 (β = 0) and t ≲ 0.4 (π/2)
  of a transient that lasts ≈ 3. **The optimal X-only strategy is "kick, then hold":** a short
  burst at the phase of the full-state transient optimum, then one linear law for everything
  below R ≈ 0.6. That second law serves both the rest of the decay and the noise floor.
  The continuous phase rotation of the network's describing function (§5.6) is the smoothed
  version of this switch.
- **β = 3π/4 is different.** Here φ_LQG − φ_tr is only 12°, and the learned switch sits low
  (Â = 0.036, R ≈ 5 N^{-1/2}). The high-gain L_big (|N| ≈ 8 at a ≈ 0.1) runs the whole decay,
  and L_small only the floor. It closes just 30 % of a gap that was 0.9 % to begin with.
- **The residual 0.6–0.8 % to the network** is the cost of two regimes instead of a continuum.
  It is within ~5 paired s.e. A third regime or a smooth gain profile would test whether that is
  all of it.

So the neural network's advantage over linear delayed feedback is now accounted for to within
0.6–0.8 % by an interpretable law: **a linear delayed-feedback controller with one amplitude
switch.** Its large-amplitude branch is the full-state transient optimum of the OA problem, and
its small-amplitude branch is (near) the LQG compensator.

### 5.8 Unknown actuation phase: robust versus adaptive control

The actuation phase β is unknown in practice (§6), so this section asks what a controller can
achieve when β is drawn from U[0, 2π) and not revealed to it.

**Theory: why no fixed law works.** Linearizing the OA equation at z = 0 with H = u e^{iβ} gives
ż = p z + ½ u e^{iβ}, with p = μ + iω₀. The plant from u to X = Re z is

  G_β(s) = ¼ [e^{iβ}/(s − p) + e^{−iβ}/(s − p̄)] = ½ [cos β (s − μ) − ω₀ sin β] / [(s − μ)² + ω₀²],

and **G_{β+π} = −G_β**. Close the loop with u = k(s)X and write the eigenvalue as λ = p + δ. To
first order in the feedback (|δ| ≪ ω₀) the non-resonant term drops out:

  δ = ¼ k(p) e^{iβ},  so the loop is stable  ⇔  |k| cos(arg k(iω₀) + β) < −4μ.

A fixed law therefore stabilizes an *arc* of β, centered at π − arg k, of width
2 arccos(4μ/|k|) < π. Any interval of width ≥ π contains a pair β, β + π, i.e. both G and −G. To
first order no fixed law can stabilize both. Beyond first order the arc can be stretched a
little (δ shifts the frequency at which k is sampled).

**Numerics** (`scripts/robust_lti.py`, `runs/robust_lti*.json`). The table gives the minimax
over 4-delay laws of the worst-case abscissa max_β α(k, β) on β-intervals of width W, centre
optimized, using Nelder–Mead with 16–24 restarts. Feasibility at W implies feasibility at every
smaller W, so the table reports the monotone envelope; at W = 1.05π a single run got stuck at
+0.0005. Where α* < 0, it also reports the β-averaged H₂ cost of the best robust law.

| W / π | 0.25 | 0.5 | 0.75 | 1.0 | 1.1 | 1.15 | 1.2 | 1.25 | 1.5 | ≥ 1.75 |
|---|---|---|---|---|---|---|---|---|---|---|
| α* | −1.07 | −0.52 | −0.34 | −0.14 | −0.086 | −0.056 | −0.002 | +0.001 | +0.027 | +0.050 = μ |
| robust ⟨J⟩_β | 0.153 | 0.193 | 0.291 | 0.552 | 0.739 | 1.09 | – | – | – | – |

The LQG floor is 0.13–0.25 at every β. **Robust stabilization by one fixed law ends at
W_c ≈ 1.2π.** The price of robustness diverges as W → W_c. At W = π it is already ≈ 3× the β-averaged LQG floor (0.19). On the
full circle the optimum is α* = μ, i.e. k → 0: the best fixed law is to do nothing.
Adaptation is therefore *necessary*, not merely helpful.

**Training** (`train_stationary.py --beta-range 0 2`, β stratified per trajectory, sync start,
T = 200, B = 64). The controllers are:
- a robust 4-delay linear law (`rob_lin`);
- a robust static network (`rob_nd2`, 64-64, lr 3·10⁻³);
- `controllers.AdaptiveGRU`. A 32-unit GRU sees tanh(5·taps), its own last output u(t − dt) (an
  efference copy) and log ⟨taps²⟩. Every 5 steps it emits the gains of a 4-delay linear law,
  u = 2 tanh(g(t)·f/2) with f = (X, X(t − τ₁), …, X(t − τ₄)).

Training of the adaptive controller is fragile. Backpropagating through 10⁴ steps of a closed
loop that is unstable at some β gives |∇| up to 10⁸–10¹⁰, and Adam at a fixed learning rate
collapsed three runs out of four:
- seed 0 never recovered;
- seed 1's best snapshot is iteration 270, after which it collapsed;
- the fine-tune collapsed after iteration 90.

`scripts/select_ckpt.py` therefore scores every snapshot on a fixed β-stratified batch and keeps
the best. A seed 2 at lr 10⁻³ trained stably but found a different, non-adaptive solution at the
floor (below).

**Evaluation** (N = 2000 Kuramoto, the same 32 sync starts per β, T = 300;
`runs/adapt_summary.json`, fig 11). J_T = ⟨N R² + λ N u²⟩ over [0, 300]. The floor is ℓ over the
last 100 time units:

| β / π | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 1.75 |
|---|---|---|---|---|---|---|---|---|
| J_T robust linear | 73 | 68 | 73 | **947** | **1587** | **1362** | 184 | 84 |
| J_T robust static net | **1487** | **1323** | 71 | 62 | 64 | 68 | 166 | **657** |
| J_T adaptive GRU (s1) | 32 | 33 | 24 | 19 | 23 | 24 | 17 | 28 |
| J_T GRU fine-tuned (+ incoherent starts) | 31 | 33 | 22 | 18 | 22 | 22 | 16 | 23 |
| J_T network trained at that β (knows β) | 5.6 | – | 5.9 | 5.9 | – | – | – | – |
| t_hit (N R² < 10): GRU fine-tuned / known β | 16 / 2.9 | 20 | 14 / 2.7 | 10 / 2.9 | 10 | 16 | 11 | 17 |
| floor: GRU fine-tuned | 2.57 | 0.73 | 0.37 | 0.58 | 1.76 | 0.64 | 0.46 | 1.00 |
| floor: LQG bound | 0.147 | 0.231 | 0.225 | 0.142 | 0.147 | 0.231 | 0.225 | 0.142 |

- Both fixed controllers fail on roughly half the circle: J_T ≈ 10³ means the network stays
  synchronized. This matches the theory: each is a single law with an arc of width ≲ 1.2π.
- The adaptive GRU desynchronizes at all 8 β. It is still far from the per-β optimum: the
  transient costs 3–5.5× more (t_hit 10–20 versus 3), and the floor is 1.6–17× the LQG bound.
  The transient gap is the price of identification. The uncontrolled dynamics do not depend on
  β, so β can only be learned from the response to the controller's own actuation, and the
  network spends ≈ 1–3 oscillation periods doing that.

**Mechanism** (`scripts/probe_adaptive.py`). For a frozen internal state the GRU law is linear, so
its transfer function at ω₀ is k_eff(t) = g₀ + Σⱼ gⱼ e^{−iω₀τⱼ}. At the floor (OA + noise, 16 β,
16 replicates; fig 11d; fig 11c shows the Kuramoto-evaluation floors):

| β / π | 0 | 0.25 | 0.5 | 0.75 | 0.875 | 1 | 1.25 | 1.5 | 1.75 | 1.875 |
|---|---|---|---|---|---|---|---|---|---|---|
| k_eff, fine-tuned | 0.16∠−55° | 1.14∠74° | 1.22∠74° | 1.15∠73° | 0.50∠61° | 0.51∠−84° | 0.88∠−85° | 0.97∠−89° | 0.81∠−89° | 0.61∠−98° |
| k_LQG | 3.00∠173° | 1.62∠141° | 2.11∠94° | 4.85∠21° | 4.64∠−1° | 3.00∠−7° | 1.62∠−39° | 2.11∠−86° | 4.85∠−159° | 4.64∠179° |

- **The GRU does not rotate its gain with β.** The LQG compensator needs arg k ≈ π − β, a full
  turn as β goes round. The GRU uses two nearly antipodal gains: k₊ ≈ 1.2∠74° on
  β ∈ [0.125π, 0.875π] and k₋ ≈ 0.9∠−89° on [π, 1.875π]. **Adaptation is a 1-bit decision,
  the sign of the actuation**, and each branch is a robust law for half the circle. This is
  exactly the structure the robust-LTI result allows: two arcs of width ≲ 1.2π cover the circle.
- The first-order criterion explains the floor profile. The margin −|k| cos(arg k + β) − 4μ is
  largest at β = π − 74° = 0.59π for k₊ and at β = 1.49π for k₋, where the floor minima are
  (0.37 at 0.5π, 0.46 at 1.5π). It vanishes near the branch boundaries β ≈ 0 and β ≈ π, where
  the floor is worst (2.6 and 1.8): there the GRU's |k| shrinks and the state is held down by
  intermittent kicks rather than by linear stability. Exactly at the boundary the optimal
  (LQG) gain is real (arg k_LQG ≈ 0 or π), which is the direction neither branch has.
- **Re-identification works.** When β jumps by π at t = 100 without a reset, k_eff flips branch
  within ≈ 5–10 time units, at the cost of a burst to N R² ≈ 3–4, and the floor recovers (fig 11e).
  Jumps by π/2 behave the same way when they cross a branch boundary.
- Fine-tuning with alternating incoherent starts sharpened the branches (|k₊| 1.1 → 1.2,
  |k₋| 0.7 → 0.95). It cut the worst floors from 5.5 to 2.4 (OA probe), and J_T by 4–16 % at 7 of 8 β (unchanged at 0.25π).
- Seed 2 (lr 10⁻³) desynchronizes equally well from synchrony (J_T 21–32) but uses one small
  gain, ≈ 0.1∠(125°–170°), at the floor for every β. That gain does not stabilize to first order, and
  the floor (1.1–4.0) is held by bursts. It is a second, non-adaptive local optimum.

**What this means.**
1. *Adaptation to an unknown actuation phase is necessary* (no fixed law covers more than
   ≈ 1.2π) *and learnable*: one recurrent controller desynchronizes at every β, and re-adapts when β jumps.
2. *It is far from optimal.* The learned adaptation is coarse: a sign bit and two robust laws,
   not β-tracking. The gap to "known β" is 3–5.5× on the transient and 1.6–17× on the floor.
3. The natural next baseline is a designed certainty-equivalence controller: estimate β̂ online
   from the response of X to u (the only β-dependence is ½ u e^{iβ}), then apply the optimal law
   rotated by −β̂. §5.9 builds it: it comes within ≈ 8 % of known-β performance, so the GRU's gap is
   a learning failure rather than the price of adaptation.
4. Training needs truncated BPTT or gradient-outlier skipping, plus a learning-rate schedule. The
   simulator already supports `tbptt`.

### 5.9 A designed adaptive baseline: EKF bank plus certainty equivalence

§5.8 leaves open whether the GRU's 3–5.5× gap is the price of not knowing β or a training
failure. A model-based adaptive controller answers this. It knows the model structure
(ω₀, Δ, K, N); only β is unknown. Code: `desync/controllers.py::CertaintyEquivalence`, tests in
`tests/test_certainty_equivalence.py`, evaluation with `scripts/eval_transient.py --ce`.

**Rotation covariance.** Put w = z e^{−iβ}. The OA drift becomes

  ẇ = (−Δ + iω₀ + K/2) w − (K/2)|w|² w + ½ u (1 − w²),

the β = 0 plant. So every full-state law for β = 0, u = κ(w), gives the corresponding optimal law
at any β as u = κ(z e^{−iβ}). β enters only through the coordinates, and output feedback is
β-dependent only because X = Re z = Re(w e^{iβ}) observes a β-dependent quadrature of w. This is
why J_LQG(β) varies by ×2 while the full-state transient bound A* = 1619 does not.

**Estimator.** Use a bank of M = 32 extended Kalman filters, one per hypothesis β_m = 2πm/M. Each
runs the exact OA drift f_m(z, u) with process noise Q = q·(Δ/N)·I (OANoise has intensity Δ/N
per real component) and measurement y = X = Re z (r = 10⁻⁸, a regularizer only).

- Prediction: a Heun mean step, then P ← Φ P Φᵀ + Q dt, where Φ = I + dt·∂f_m/∂(Re z, Im z).
  With A₁ = a − K|z|² − u e^{−iβ_m} z and A₂ = −(K/2) z², the Jacobian is
  [[Re(A₁+A₂), −Im(A₁−A₂)], [Im(A₁+A₂), Re(A₁−A₂)]].
- Update: innovation e_m = X − Re ẑ_m, with S_m = P_xx + r.
- Posterior over hypotheses: log w_m += −½(e_m²/S_m + log S_m), normalize, then hazard mixing
  w ← (1 − h) w + h/M. This is a Markov prior on β, which keeps every hypothesis alive so that β
  jumps are re-identified.
- Initialization from the quarter-period tap: ẑ = X(t) + i X(t − π/2ω₀), which is exact for a
  pure rotation at ω₀, with P_yy = 10⁻².

**Control (certainty equivalence).** With m* = argmax w and ŵ = ẑ_{m*} e^{−iβ_{m*}}:

  u = −2 tanh(½ k(|ẑ|)·(Re ŵ, Im ŵ)),  k = s k_tr + (1 − s) k_LQR,  s = σ((ln|ẑ| − ln r_sw)/0.3),

where k_tr = (5.22, 3.82) is the best saturated linear transient law (`runs/oa_transient_bound.json`),
k_LQR = (4.32, 1.96) is the β = 0 LQR gain (λ = 0.1), and r_sw = 0.1. With the EKF estimate the
small-amplitude branch is the LQG compensator (separation). The **oracle** is the same controller
with the bank reduced to the true β (M = 1).

**Tuning (Kuramoto, β = π/2, 8 starts, T = 150; oracle A = 1748).** The hazard (10⁻³ to 10⁻⁵ per
step) barely matters, so h = 10⁻³ was kept. The process-noise multiplier q trades transient
against floor:

| q | 0.3 | 1 | 3 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|
| A | 2045 | 1816 | 1843 | 1959 | 2153 | 2425 |
| floor N⟨R²⟩ | 0.44 | 0.19 | 0.18 | 0.17 | – | – |

q = 1 was used. At q < 1 the filter trusts the OA model more than the finite-N network warrants.

**Results** (N = 2000 Kuramoto, the same 32 sync starts as §5.8, T = 300, λ = 0.1; fig 11b,c):

| β / π | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 1.75 |
|---|---|---|---|---|---|---|---|---|
| J_T CE (β unknown) | 5.90 | 5.87 | 6.35 | 6.55 | 6.04 | 6.36 | 6.34 | 6.32 |
| J_T CE oracle (β known) | 5.64 | 5.35 | 5.83 | 6.00 | 5.64 | 5.35 | 5.83 | 6.00 |
| J_T network trained at that β | 5.62 | – | 5.86 | 5.95 | – | – | – | – |
| J_T GRU fine-tuned | 31.1 | 33.1 | 22.2 | 17.6 | 22.0 | 21.9 | 15.5 | 23.1 |
| A CE / oracle (paired) − 1 | +4.4 ± 1.2 % | +9.5 ± 2.6 % | +8.1 ± 2.0 % | +8.5 ± 2.0 % | +7.0 ± 1.1 % | +19 ± 5 % | +8.0 ± 1.7 % | +4.5 ± 1.2 % |
| t_hit CE / oracle | 2.9 / 2.8 | 3.0 / 2.8 | 2.9 / 2.7 | 2.9 / 2.8 | 2.9 / 2.8 | 3.1 / 2.8 | 2.9 / 2.7 | 2.8 / 2.8 |
| floor CE | 0.170 | 0.262 | 0.294 | 0.196 | 0.168 | 0.263 | 0.290 | 0.195 |
| floor CE oracle | 0.153 | 0.234 | 0.223 | 0.143 | 0.153 | 0.234 | 0.223 | 0.143 |
| floor LQG bound | 0.147 | 0.231 | 0.225 | 0.142 | 0.147 | 0.231 | 0.225 | 0.142 |
| β̂ error at T, median / 90 % | 0° / 11° | 11 / 23 | 11 / 34 | 11 / 55 | 0 / 11 | 11 / 23 | 11 / 34 | 22 / 45 |

(The grid spacing is 11.25°.)

- **With β unknown, the designed controller is within 4–19 % of its oracle on A** (typically
  7–9 %). It is within 3–10 % of the networks trained at a known β, and it beats the adaptive GRU
  by 2.4–5.6× on J_T. t_hit is unchanged (≈ 2.9 versus 2.8). The oracle itself reproduces the
  known-β networks (A 1646 / 1681 / 1758 versus 1638 / 1685 / 1740) and the LQG floor (within 4 %).
- **Identification from synchrony is almost free.** On the OA surrogate β̂ is within 20° after a
  median of 0.12 time units (max 0.56), with a mean error of 9.7° at t = 0.5. That is ≪ one
  oscillation period, against the GRU's 1–3 periods.
- **β jumps** (OA, β → β + π at t = 100, no reset): the bank re-identifies in a median of 3–13 time
  units. The burst peaks at N R² ≈ 0.5–1.5 (GRU: 2.7–4), and the floor afterwards is 0.18–0.25,
  the LQG level.
- **The floor gap (1.1–1.4× the oracle) is a dual-control effect.** The Fisher information about β
  per unit time is set by the controller's own actuation. Here ∂_β ż = (i/2) u (e^{iβ} + e^{−iβ} z²)
  ≈ (i/2) u e^{iβ} at small |z|, and the noise intensity is Δ/N per component, so

    I_β ≈ (u²/4) / (Δ/N) = N u² / (4Δ).

  - From synchrony, u ≈ ±2 saturated gives I_β ≈ 4·10⁴ per time unit. Lock is then limited by
    the filter transient, not by information.
  - At the floor, N⟨u²⟩ ≈ 0.34–0.73 (measured), so I_β ≈ 2–4 per time unit. The hazard-mixed
    posterior remembers about 1/(h/dt) ≈ 20 time units, so σ_β ≈ (I_β·20)^{−1/2} ≈ 0.1–0.15 rad
    ≈ 6–9°. That is about one grid cell, matching the measured median error and its tail.
  - The controller works so well at the floor that it stops exciting the parameter it needs.
    This is the classic dual-control trade-off, and it costs 10–40 % of floor. The cost is small
    in J_T because the floor is ≈ 1/30 of the transient.

**What this means.**
1. With the model structure known, **unknown β is essentially a solved problem**. Rotation
   covariance reduces it to identifying one angle, and synchrony makes that angle observable
   within a fraction of a period (SNR ∝ N R²). The remaining cost is ≈ 8 % on the transient and
   ≈ 20 % on the floor.
2. The GRU's 3–5.5× gap is therefore **not a fundamental price of adaptation**. It is a learning
   failure. BPTT through a stiff, chaotic closed loop found a 1-bit sign-identification policy
   with two robust laws (§5.8), not the continuous β-tracking policy that exists and is
   near-optimal.
3. The fair benchmark for learned adaptive control is this CE controller. A learned controller
   should matter where the CE controller's assumptions break: unknown or drifting Δ, ω₀, K, or N;
   non-Lorentzian frequency distributions where the OA reduction fails; or partial observation
   with filtering (LFP-like) measurement. That is where to look for a qualitative advantage. An
   imitation or distillation route (train the GRU on CE trajectories, then fine-tune) is the
   obvious way to repair the GRU's optimization.

### 5.10 Model uncertainty beyond β

§5.9 assumed the model structure (ω₀, Δ, K, Lorentzian g) known and only β unknown. Here the true
plant differs from the nominal model (ω₀ = 1, Δ = 0.05, K = 0.2, Lorentzian) that the designed
controllers assume and the networks were trained on. One parameter changes at a time:

- ω₀ ∈ {0.8, 0.9, 1.1, 1.25};
- Δ ∈ {0.035, 0.065}, i.e. μ = 0.065 / 0.035, R_sync = 0.81 / 0.59;
- K ∈ {0.16, 0.25}, i.e. μ = 0.03 / 0.075;
- a **Gaussian** g(ω) with the same K_c (σ = Δ√(π/2)), for which the OA reduction does not hold
  (R_sync = 0.94).

Everything runs on N = 2000 Kuramoto with 32 sync starts (seed 7), T = 300. There is no noise term,
so all controllers see the same starts and per-start transient areas are paired. Scripts:
`scripts/misspec_sweep.sh`, `scripts/misspec_sweep2.sh`, `scripts/summarize_misspec.py` →
`runs/misspec_summary.json`; figure 13.

**Controllers.**

- **CE, β bank:** the controller of §5.9 with the *nominal* model, M = 64.
- **CE, β known:** the same controller told the true β, still with the nominal model.
- **CE, true model:** the β bank with the true (ω₀, Δ, K) and the LQR gain recomputed for them.
  This is the reference: β unknown, model right.
- **CE, joint (β, ω₀) bank:** 64 β × 13 ω₀ ∈ [0.7, 1.3] hypotheses. Each model has its own drift
  (μ + iω₀,m) and its own LQR gain. This is the designed answer to frequency uncertainty.
- **Neural:** the transient-trained network at the nominal plant (β = 0, so it knows β).
- **Linear:** the H₂-optimal 4-delay law at the nominal plant.

**Results.** Transient area A relative to the true-model CE, paired over 32 starts (± 1 s.e.):

| true plant | R_sync | CE β known, nominal | CE β bank, nominal | CE joint (β, ω₀) | neural, nominal | linear 4-delay, nominal |
|---|---|---|---|---|---|---|
| nominal | 0.71 | −6.0 ± 1.6 % | 0 | −0.1 ± 1.6 | −6.5 ± 1.7 | +10 ± 3 |
| ω₀ = 0.8 | 0.71 | +4.2 ± 2.3 | **+21 ± 4** | **+3.5 ± 1.7** | **+31 ± 5** | +30 ± 6 |
| ω₀ = 0.9 | 0.71 | −0.9 ± 0.8 | +5.4 ± 2.3 | +4.2 ± 1.7 | +10 ± 2 | +22 ± 3 |
| ω₀ = 1.1 | 0.71 | −3.9 ± 1.5 | +2.5 ± 2.1 | +1.5 ± 1.7 | −2.8 ± 1.6 | +6 ± 3 |
| ω₀ = 1.25 | 0.71 | −0.7 ± 1.8 | +7.9 ± 3.2 | +0.7 ± 2.4 | −1.7 ± 2.4 | −2 ± 2 |
| Δ = 0.035 | 0.81 | −5.4 ± 1.3 | +0.2 ± 1.0 | −0.3 ± 1.2 | −3.3 ± 1.7 | +19 ± 5 |
| Δ = 0.065 | 0.59 | −4.4 ± 1.0 | −0.2 ± 0.5 | +5.5 ± 3.5 | −4.6 ± 1.0 | +9 ± 2 |
| K = 0.16 | 0.62 | −5.0 ± 1.2 | +1.1 ± 0.9 | +1.3 ± 1.3 | −5.5 ± 1.1 | +8 ± 2 |
| K = 0.25 | 0.78 | −4.6 ± 0.9 | +1.1 ± 0.9 | +2.8 ± 1.9 | −3.9 ± 1.1 | +17 ± 4 |
| Gaussian g | 0.94 | **−23 ± 2** | 0 † | −1.8 ± 5.0 | **−18 ± 3** | +11 ± 6 |

† For the Gaussian there is no true OA model, so the reference *is* the nominal-model β bank.

At β = 0.1π, off the grid of every bank (designed controllers only), the pattern is the same:

- ω₀ = 0.8: β bank +6.0 ± 1.7 %, joint +1.0 ± 0.6 %.
- ω₀ = 1.25: β bank +9.6 ± 3.9 %, joint +0.1 ± 1.0 %.
- Gaussian: β known −25 ± 3 %, joint −8.7 ± 3.9 %.

Floors are within 10–15 % of the reference everywhere except the joint bank under the Gaussian
(0.04–0.05 against 0.015). With the true model, M = 32 and M = 64 give the same cost at β = 0.1π
(+5.1 % over the oracle). So the on-grid β values of §5.9 did not flatter the 32-model bank on
Kuramoto, although a worst-case-offset OA test showed a resolution effect over the first 10 time
units.

**What the numbers say.**

1. **Within the OA family only ω₀ matters.** Mis-specified Δ or K (μ between 0.03 and 0.075, R_sync
   between 0.59 and 0.81) costs the β bank ≤ 1 %. The amplitude parameters enter the control
   problem only through μ, and the closed loop is far from marginal: its linear abscissa is −0.3 to
   −1.2 depending on β (`runs/blend_results.json`), against μ ≈ 0.05.
2. **A frequency error is absorbed into β̂.** Under ω₀ = 0.8 the β bank settles on β̂ biased by 17°
   (three grid cells). β and ω₀ both rotate the phase of the response, so the bank picks the β that
   best fits a model rotating at the wrong rate: the parameters are confounded. Told the true β, the
   nominal model loses only 0–4 % at β = 0. Yet off-grid at ω₀ = 0.8 the β-informed controller is
   *worse* (+13.7 %) than the bank (+6.0 %): an *effective* β̂ partly compensates the frequency error.
3. **The joint (β, ω₀) bank removes the frequency penalty.** It identifies ω₀ exactly on the grid
   for all four frequency errors and both β (fig 13c), and stays within 0–4 % of the true-model
   controller. The extra cost is negligible: 832 two-state EKFs.
4. **Estimating a parameter that is not the one that is wrong backfires.** Under Δ = 0.035 / 0.065 and
   the Gaussian g, the joint bank explains the mismatch with a spurious ω̂₀ at the grid edge (0.70 or
   1.30). This costs up to +5.5 % on A under Δ = 0.065. Under the Gaussian it reaches a median β̂
   error of 40–50° and a floor 3× higher, although its transient is slightly better. This is the
   structural-identifiability problem of adaptive control: a richer model class helps only if it
   contains the truth.
5. **Structural mismatch is where the model-based approach is weakest.** For the Gaussian g (no OA
   reduction), identifying β costs the OA-based bank 23–25 % (CE β known vs. β bank). The network,
   which was trained on the Lorentzian but is told β, is 18 % better than the bank. Under parametric
   mismatch the network behaves like a fixed nominal design. It is robust to ω₀ > 1 and to Δ, K, but
   loses 10–31 % for ω₀ < 1, because its delays are tuned to the nominal period.
6. **Consequence for learning.** Parametric uncertainty in (β, ω₀, Δ, K) is handled by a designed
   bank to within a few percent, so a learned controller cannot win much there. The open regime is
   *structural* mismatch: non-Lorentzian g, where no low-dimensional model is exact, combined with
   unknown β. There, the best designed controller pays ≈ 25 % for β identification. A recurrent
   controller trained across frequency distributions (Lorentzian, Gaussian, bimodal) and β is the
   experiment that can show whether learning beats design. It needs the GPU.

## 6. Consequences for the project

- In the steady-state regime the learning problem has a known answer. The neural
  controller's job there is at most to *find* the LQG compensator from data, which
  matters when β, Δ, ω₀ are unknown. It cannot beat linear theory.
- The transient is where training on the right objective pays: 20–30 % over the
  steady-state-optimal design. But it is not where *nonlinearity* pays much. The full-state
  N → ∞ optimum is linear plus saturation to 1 %, and the network's edge over trained linear delayed
  feedback is 0.9–4.1 % on A (confirmed with longer linear training). Its describing function
  rotates with amplitude from the full-state transient optimum to the LQG compensator (§5.6).
  Two linear delayed laws with one learned amplitude switch ("kick, then hold") recover 80 % of
  that edge and come within 0.6–0.8 % of the network (§5.7). A paper-level claim should
  therefore be "learned controllers reach two analytic bounds (LQG floor, OA transient bound)
  with one set of weights, and their structure distils to a switched linear law whose branches
  are the two optimal laws", not "neural beats linear".
- The remaining open direction where learning should matter qualitatively is robustness /
  adaptation to unknown or drifting β (and Δ, ω₀). A controller trained at one β is linearly
  unstable at another (§5.2). §5.8 shows that adaptation is necessary: no fixed law covers more
  than ≈ 1.2π of β. A GRU learns a coarse version of it (identify the sign, then use one of two
  robust laws) and desynchronizes at every β, at 3–5.5× the known-β cost. A designed EKF-bank
  certainty-equivalence controller (§5.9) gets within ≈ 8 % of known-β with the model structure
  known. So unknown β alone is not where learning wins. The case for learning is model uncertainty
  beyond β (Δ, ω₀, K, non-Lorentzian g(ω), filtered or partial observation), with the CE
  controller as the baseline to beat. §5.10 narrows this further. Parametric uncertainty
  (ω₀, Δ, K) is also handled by design: a joint (β, ω₀) bank stays within ≈ 4 %. The remaining
  opening is structural mismatch (non-Lorentzian g), where the OA-based estimator pays ≈ 25 % for β.
- β is physically the phase between the recorded quadrature and the effective
  stimulation quadrature (phase-response-curve phase relative to the LFP). It is
  unknown in practice, and §2 shows the attainable floor varies by ×2 with β.
  Adapting the delays/filter to β is the natural job for learning.
