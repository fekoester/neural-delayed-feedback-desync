# Baseline models for delayed-feedback / RL desynchronization

Compiled 2026-12-14. Every value below is tagged with where it was read. Tags:

- **[P]**: read in the primary paper (arXiv LaTeX source or full text).
- **[C]**: read in the authors' official code.
- **[S]**: read in a *secondary* source (a later paper that restates the method). The source is named. Treat these values as unverified for the original paper.
- **[snippet]**: appeared only in a web-search snippet of the original PDF. Not verified.
- **NOT FOUND**: not available in any source I could read. What I tried is listed.

### Access limits (important)

These originals could **not** be read in this session:

| Paper | What I tried | Result |
|---|---|---|
| Rosenblum & Pikovsky, PRL 92, 114102 (2004) | arXiv API (no arXiv version); journals.aps.org (HTTP 403 from APS); the authors' PDF at `www.stat.physik.uni-potsdam.de/~pikovsky/pdffiles/2004/PRL14102.pdf` | Host added to the environment allowlist, but the download was **denied by the session's permission classifier** |
| Rosenblum & Pikovsky, PRE 70, 041904 (2004) | arXiv (none); APS (paywall) | Only the PubMed abstract was read |
| Popovych, Hauptmann & Tass, PRL 94, 164102 (2005) | arXiv (none); APS; PubMed | Only the abstract was read |
| Popovych, Hauptmann & Tass, Biol. Cybern. 95, 69 (2006) | Springer (host not allowed); PubMed | Only the abstract was read |
| Popovych, Hauptmann & Tass, J. Biol. Phys. 34, 267 (2008) (PMC2585627) | PMC record is PDF-only; PDF download returned a reCAPTCHA page | Only the abstract was read |
| Hauptmann et al., PRE 76, 066209 (2007), multisite DF | PubMed | Only the abstract was read |
| Scholarpedia "Desynchronization (computational neuroscience)" | Host not allowed | Not read |

Sources that **were** read in full:

- Krylov, Dylov & Rosenblum, arXiv:1909.12154v2 (LaTeX `RL_resub.tex`, equivalent to Chaos 30, 033126).
- The official code, github.com/cviaai/RL-DBS (shallow clone).
- Krylov et al., IJCAI 2020, arXiv:2002.10948.
- Ott & Antonsen, arXiv:0806.0004 (Chaos 18, 037113).
- Tyulkina, Goldobin, Klimenko & Pikovsky, arXiv:1804.05326 (PRL 120, 264101).
- Secondary restatements:
  - Rosenblum 2020, arXiv:2006.14355.
  - Montaseri et al. 2013, arXiv:1305.4405.
  - Gjurchinovski, Urumov & Vasilkoski, "Desynchronization of systems of coupled Hindmarsh-Rose oscillators", arXiv:1105.5942.
  - Pikovsky & Rosenblum review, arXiv:1504.06747.
  - Popovych, Lysyansky, Rosenblum, Pikovsky & Tass, PLoS ONE 12, e0173363 (2017), PMC5342235.
  - Popovych, Lysyansky & Tass, Sci. Rep. 7, 1033 (2017), PMC5430852.
  - Popovych & Tass, Front. Physiol. 2018, PMC5799832.

To fill the NOT FOUND items, drop the PDFs of PRL 92 114102, PRE 70 041904, PRL 94 164102 and Biol. Cybern. 95 69 into the repo, or allow the download.

---

## 1. Rosenblum & Pikovsky 2004 (PRL 92, 114102; PRE 70, 041904)

### 1.1 What was read about the originals

- **PRL abstract [P, PubMed 15089140]:** "We propose a technique to control coherent collective oscillations in ensembles of globally coupled units (self-sustained oscillators or maps). We demonstrate numerically and theoretically that a time delayed feedback in the mean field can, depending on the parameters, enhance or suppress the self-synchronization in the population."
- **PRE abstract [P, PubMed 15600432]:** "We suggest a method for suppression of synchrony in a globally coupled oscillator network, based on the time-delayed feedback via the mean field. ... we present numerical results for different models of coupled bursting neurons. A theory is developed based on the consideration of the synchronization transition as a Hopf bifurcation."
- **Models used in the PRL [snippet]:** a search-engine summary of the PRL PDF says it uses "Hindmarsh-Rose and Rulkov" neuron models, with ensembles of N = 500 and N = 2000. It also gives a garbled mention of "0.08" and a delay "near 147". **Not verified.**
- **Rössler ensemble [S, Rosenblum 2020, arXiv:2006.14355, Eq. (ros)].** This paper cites RP-PRL-2004 for the Kuramoto transition of a globally coupled Rössler ensemble with ε_cr ≈ 0.05:

  $$\dot x_k=-\omega_k y_k-z_k+\varepsilon X+\cos\psi\,P(t),\quad \dot y_k=\omega_k x_k+0.15y_k+\sin\psi\,P(t),\quad \dot z_k=0.4+z_k(x_k-8.5),$$

  with ω_k ~ Gaussian(mean 1, sd 0.02). The parameters are the 2020 paper's. Whether the 2004 PRL used the same values is **NOT FOUND**.

### 1.2 Feedback law (as restated by later papers)

**Differential linear delayed feedback (LDF) [S]:**

$$C(t)=K\,[X(t-\tau)-X(t)]$$

- arXiv:1105.5942, Eq. (6), with variable τ(t): "$F_2(t)=K\left[X(t-\tau(t))-X(t)\right]$". The paper attributes the delayed-feedback approach to RP 2004.
- PLoS ONE 2017, Eq. (6): $I_{stim}=K(x(t-\tau)-x(t))$, citing refs [55, 56] = RP PRL and RP PRE.
- Front. Physiol. 2018, Eq. (8), "(Rosenblum and Pikovsky, 2004a,b)".

**Where it enters.** In the restatements it is added to the voltage-like (first) equation of every unit: $\dot x_i = \dots + F_1 + F_2$ (arXiv:1105.5942, Eqs. 1–3).

**Filtering of the mean field in the 2004 originals:** **NOT FOUND**.

- Later Popovych et al. (PLoS ONE 2017, Eq. 5) filter the LFP with a damped oscillator, $\ddot u+\alpha_d\dot u+\omega^2u=k_f\,\mathrm{LFP}(t)$, and use $x=\dot u$, with $\alpha_d=k_f=0.008$ (ms units) [S]. This is their own processing step, not necessarily RP's.
- The review arXiv:1504.06747 (Sec. "Control of collective synchrony") says that RP's control is "vanishing stimulation": the constant component of the feedback can be removed, and the stimulation tends to zero once synchrony is suppressed [S].

**Phase-shift view [S, Montaseri et al. 2013, arXiv:1305.4405, Eq. 2].** At the macroscopic level the controlled system is the normal form

$$\dot Z=(\xi+i\omega_0)Z-|Z|^2Z+e^{i\beta}u,$$

and "In Ref. [RP-PRE-2004] some of us have shown that β inevitably appears in the normal form equation of the forced globally coupled system."

### 1.3 Suppression factor

$$S=\sqrt{\frac{\mathrm{var}(X)}{\mathrm{var}(X_f)}}$$

Here X is the mean field without feedback and X_f the mean field with feedback (arXiv:1105.5942, Eq. 8) [S]. Krylov et al. 2020 use the same thing as a std ratio (§3.6).

The exact definition in RP 2004 is **NOT FOUND**.

### 1.4 Hindmarsh–Rose ensemble with LDF (secondary reproduction, arXiv:1105.5942) [S]

$$\dot x_i=y_i-x_i^3+3x_i^2-z_i+3+F_1+F_2,\quad \dot y_i=1-5x_i^2-y_i,\quad \dot z_i=0.006[4(x_i+1.56)-z_i],$$

with $F_1=K_{MF}X$, $X=N^{-1}\sum x_i$, $F_2=K[X(t-\tau)-X(t)]$.

Parameters:

- The units are identical (I = 3).
- N = 1000, K_MF = 0.08.
- Mean-field period without control T ≈ 175.

Results:

- Suppression islands lie around τ/T ≈ (2n+1)/2.
- The maximum S is about 15 in the scanned range.

### 1.5 Parameter table (RP 2004 originals)

| Quantity | Value | Source |
|---|---|---|
| Models | HR and Rulkov (PRL); "different models of coupled bursting neurons" (PRE) | [snippet]; [P abstract] |
| N | 500 and 2000 (PRL figures) | [snippet], unverified |
| Coupling ε | NOT FOUND ("0.08" in snippet; K_MF = 0.08 in 1105.5942) | [snippet]/[S] |
| I_i distribution | NOT FOUND | — |
| Feedback formula | K[X(t−τ) − X(t)] | [S] ×3 |
| Variable receiving the feedback | first (voltage) equation | [S] |
| Filtering | NOT FOUND | — |
| Integration step, noise | NOT FOUND | — |
| Suppression factor | sqrt(var X / var X_f) | [S] |

### 1.6 Simulator spec (RP-style LDF baseline; defaults assembled from secondary sources)

```yaml
rp_ldf:
  feedback: "C(t) = K * (X(t - tau) - X(t))"   # [S] PLoS ONE 2017 Eq.6; 1105.5942 Eq.6
  enters: "added to dx_i/dt of every unit"      # [S]
  ensemble_A_bvdp:                               # use BvdP of Sec. 3 (Krylov/Rosenblum 2020)
    N: 1000
    eps: 0.03
    I: "Normal(0.6, 0.1)"
  ensemble_B_hr_identical:                       # [S] arXiv:1105.5942
    N: 1000
    I: 3.0
    K_MF: 0.08
    T_mean_field: 175
  scan: {K: "grid", tau_over_T: "0..2 (islands near 0.5, 1.5)"}
  metric: "S = std(X_uncontrolled)/std(X_controlled)"
  dt: "NOT FOUND in RP; use RK4 dt=0.2 (BvdP, Krylov) / 0.1 (HR, Krylov)"
  noise: "NOT FOUND (none in restatements)"
```

---

## 2. Popovych, Hauptmann & Tass (PRL 94, 164102, 2005; Biol. Cybern. 95, 69, 2006; J. Biol. Phys. 34, 267, 2008; Hauptmann et al. PRE 76, 066209, 2007)

### 2.1 What was read about the originals

- **PRL 2005 abstract [P, PubMed 15904229]:** "nonlinear delayed feedback opens up novel means for the control of synchronization ... a demand-controlled method for powerful desynchronization, which does not require any time-consuming calibration ... robustness against variations of system parameters, even in strongly coupled ensembles."
- **Biol. Cybern. 2006 abstract [P, PubMed 16614837]:** "applying it to different generic oscillator networks as well as to a population of bursting neurons. Nonlinear delayed feedback specifically counteracts abnormal interactions and, thus, restores the natural frequencies of the individual oscillatory units ... enables to strongly detune the macroscopic frequency of the collective oscillation."
- **J. Biol. Phys. 2008 abstract [P, PubMed 19669477]:** "twofold impact ... synchronizing and, mostly, desynchronizing effects. By means of a model equation for the mean field, we explore the existence and stability of the feedback-induced desynchronized states."
- **Hauptmann et al. 2007 abstract [P, PubMed 18233906]:** multisite delayed feedback "applied through a small number of electrodes ... Different arrangements of the delays cause different spatial patterns of synchrony."

### 2.2 Stimulation signal (as restated by Popovych et al. 2017, co-authored by Tass) [S, PLoS ONE 2017, PMC5342235, "Feedback stimulation protocols"]

> "we represent the measured mean field ... in the form of an analytic complex signal Z(t) = x(t) + iy(t), where the variable x(t) is the filtered LFP ... and the corresponding y(t) signal can be calculated from x(t) by means of Hilbert transform. In a simple realization, which we use in this study, y(t) can be approximated by the time-shifted filtered LFP, y(t) = x(t − T/4) ... The stimulation signal of the NDF reads S(t) = KZ²(t)Z*(t − τ) ... we consider only the real part of S(t)".

The paper cites refs [57, 61] = PHT PRL 2005 and Biol. Cybern. 2006 for this form.

$$S(t)=K\,Z^2(t)\,\overline{Z}(t-\tau),\qquad Z=x+iy$$

$$I_{stim}=\mathrm{Re}\,S=K\,x(t-\tau)\,[x^2(t)-y^2(t)]+2K\,x(t)\,y(t)\,y(t-\tau)\qquad\text{(PLoS ONE 2017, Eq. 7)}$$

(Check: $\mathrm{Re}[(x+iy)^2(x_\tau-iy_\tau)]=(x^2-y^2)x_\tau+2xy\,y_\tau$.)

Linear DF for comparison: $I_{stim}=K(x(t-\tau)-x(t))$ (Eq. 6).

### 2.3 Reported scaling [S, PLoS ONE 2017, "Efficacy of linear and nonlinear delayed feedbacks"]

> "The NDF stimulation ... does not cause any bifurcation, but the amplitude of the mean field is gradually suppressed and decays ∼K^{−1/2} as the stimulation intensity K increases [57, 61]. For a network of two interacting populations, where only one population is measured and stimulated, the mean field of the stimulated neurons decays ∼K^{−1/3} [63 = Popovych & Tass PRE 82, 026204 (2010)]."

Further findings [S, same paper]:

- NDF desynchronization regions occupy more than 65 % of the (τ, K) plane, independent of K.
- For LDF the fraction shrinks from about 35 % at small K to about 4 % at large K.

Demand-controlled behaviour: the stimulation amplitude decreases as synchrony is suppressed.

- The PRL abstract says "demand-controlled" [P].
- The review arXiv:1504.06747 states that the NDF variant is "however not vanishing" [S], unlike RP's vanishing LDF. With R ∝ K^{−1/2} and S ∝ K|Z|³, the residual stimulus scales ∝ K^{−1/2}.
  - The exponent of the residual stimulus is my inference and is **not stated in any source read**.

### 2.4 Items NOT FOUND for PHT originals

| Quantity | Status |
|---|---|
| Phase-oscillator model equations (exact form, which term S enters, Re vs Im) | NOT FOUND |
| How Z is obtained in the phase model (e.g. Z = mean of e^{iψ}?) | NOT FOUND (the 2017 restatement for neurons uses Hilbert or a quarter-period shift) |
| N, coupling K (intrinsic), frequency distribution, noise intensity, τ range | NOT FOUND |
| Real-valued version for limit-cycle units | Only the 2017 restatement (Eq. 7 above) [S] |
| Integration step | NOT FOUND |
| Multisite (Hauptmann 2007) delays/electrode layout | NOT FOUND (abstract only) |

### 2.5 Simulator spec (PHT NDF; formula from the [S] restatement, ensemble choices marked)

```yaml
pht_ndf:
  measured: "x(t) = mean field (filtered); y(t) = Hilbert(x) or x(t - T/4)"   # [S] PLoS ONE 2017
  Z: "x + i y"
  S_complex: "K * Z(t)**2 * conj(Z(t - tau))"                               # [S] PLoS ONE 2017
  S_applied_real: "K*x(t-tau)*(x^2 - y^2) + 2*K*x*y*y(t-tau)"               # [S] Eq.7
  enters: "added to the voltage (first) equation of every stimulated unit"   # [S]
  expected: "mean-field amplitude ~ K^-1/2 (single population)"            # [S] citing PHT 2005/2006
  phase_oscillator_version: "NOT FOUND -- how S enters psi_j' must be taken from PRL 94 164102"
  ensemble: "USER CHOICE (not from source): e.g. BvdP of Sec.3 or the Kuramoto/OA model of Sec.4"
  filter_option: "u'' + a_d u' + w^2 u = k_f LFP, x = u', a_d = k_f = 0.008 (ms units)"  # [S] Eq.5
```

---

## 3. Krylov, Dylov & Rosenblum 2020 (Chaos 30, 033126; arXiv:1909.12154) and official code

Paper source: arXiv:1909.12154v2 LaTeX (`RL_resub.tex`).

Code: github.com/cviaai/RL-DBS. The paper says "code ... available upon request". The public repo is the companion of the IJCAI-20 paper (arXiv:2002.10948) by the same first and last authors and contains the BvdP env used for both.

### 3.1 Models [P, Sec. II.A]

**Bonhoeffer–van der Pol (Eq. 1):**

$$\begin{cases}\dot x_k=x_k-x_k^3/3-y_k+I_k+\varepsilon X+\mathcal C(t)\\ \dot y_k=0.1\,(x_k-0.8y_k+0.7)\end{cases}\qquad X=N^{-1}\sum_k x_k$$

- "currents $I_k$ ... Gaussian distribution with the mean 0.6 and standard deviation 0.1".
- For sub-threshold coupling the mean fields sit at X₀ ≈ −0.27, Y₀ ≈ 0.55.
- ε = 0.02 gives chaotic collective dynamics.

**Hindmarsh–Rose, bursting (Eq. 2):**

$$\begin{cases}\dot x_k=3x_k^2-x_k^3+y_k-z_k+I_k+\varepsilon X+\mathcal C(t)\\ \dot y_k=1-5x_k^2-y_k\\ \dot z_k=0.006\,[4(x_k+1.56)-z_k]\end{cases}$$

"$I_k$ ... Gaussian distribution with the mean 3 and the standard deviation 0.02."

**Noise:** none. The equations are deterministic. No noise is mentioned in the Chaos paper.

The IJCAI paper adds observation noise N(0, σ_x²) and action noise N(0, σ_a²) only in a robustness study [P, arXiv:2002.10948].

### 3.2 Action [P, Sec. II.C]

$$\mathcal C(t)=\sum_n A_n\,\mathcal P(t_n),\qquad -A_{max}\le A_n\le A_{max},\quad t_n=n\Delta$$

Pulse shapes:

- **Rectangular:** $\mathcal P=1$ for $t_n\le t<t_n+\tau_1$, else 0.
- **Charge-balanced:** $1$ on $[t_n,t_n+\tau_1)$, $-\tau_1/\tau_2$ on $[t_n+\tau_1,t_n+\tau_1+\tau_2)$, else 0.

The action enters the **first (voltage) equation** of every unit.

"The stimuli actions were restricted to take values in the range −1 ≤ A_max ≤ 1" [P, Sec. III.A].

Energy measure (Eq. 3): $A_\text{total}=(N_s\Delta)^{-1}\sum_{n=1}^{N_s}|A_n|$.

### 3.3 Observation [P]

"the PPO optimization will then rely only on the mean field array $X_\text{state}$ that contains a set of size M of the most recent values of the mean field X, typically corresponding to a single period."

M = 160 ("corresponds to a single period of X(t)") for both models.

### 3.4 Reward [P, Eqs. 4–6]

General form:

$$R[t_n]=-\sum_{j=0}^{2}\alpha_j\big(X(t_n)-\langle X_\text{state}\rangle_n\big)^j-\beta|A_n|,\qquad \langle X_\text{state}\rangle_n=M^{-1}\sum_{l=1}^{M}X(t_{n-l+1})$$

BvdP:

$$R_\text{bvdp}=-\big(X(t_n)-\langle X_\text{state}\rangle_n\big)^2-2|A_n|$$

HR:

$$R_\text{burst}=-2\big(X(t_n)-\langle X_\text{state}\rangle_n\big)^2-0.01|A_n|$$

Discount γ = 0.99.

### 3.5 RL algorithm [P, Sec. III.A]

- PPO-Clip (stable-baselines PPO2), Actor-Critic.
- Two MLPs, each with 2 hidden layers of 64 units and tanh activations, in TensorFlow.
- Hyperparameters:

| hyperparameter | value | hyperparameter | value |
|---|---|---|---|
| gamma | 0.99 | n_steps | 128 |
| ent_coef | 0.01 | learning_rate | 0.00025 |
| vf_coef | 0.5 | max_grad_norm | 0.5 |
| lam | 0.95 | nminibatches | 4 |
| noptepochs | 4 | cliprange | 0.2 |

- Training: "fixed to last 10 million steps".
- Error bars: std over 16 independent experiments.

### 3.6 Protocol and reported numbers [P]

**Integration:** "standard Runge–Kutta ... δ = 0.2 in the Bonhoeffer-van der Pol ... δ = 0.1 in the bursting Hindmarsh-Rose". τ₁, τ₂ and Δ are given in units of δ.

**BvdP** (N = 1000, M = 160):

- Pulses:
  - Rectangular: τ₁ = 1, Δ = 5 (Fig. 4).
  - Charge-balanced: τ₁ = 1, τ₂ = 2, Δ = 2 (Fig. 5 caption, verbatim).
- Timing: control on at t = 1000, off at t = 4000; steady state from t ≈ 1200.
- ε = 0.03: X₀ ≈ −0.2676 ± 0.0010, and actions reach ~0.02 after ~300 steps.
- ε = 0.02 (chaotic): X₀ ≈ −0.2596 ± 0.0001.
- Charge-balanced pulses: X₀ ≈ −0.2673 ± 0.0029 (regular) and −0.2615 ± 0.0010 (chaotic).

**HR** (ε = 0.2, N = 5000, M = 160):

- Pulses: rectangular τ₁ = 1, Δ = 5; charge-balanced τ₁ = 1, τ₂ = 5, Δ = 8.
- Timing: on at t = 500, off at t = 2000; t_steady ≈ 700.
- X₀ = −0.8754 ± 0.0156 (rectangular) and −0.8756 ± 0.0003 (charge-balanced).

**Suppression coefficient:** $S=\mathrm{std}[X_\text{uncontrolled}]/\mathrm{std}[X_\text{controlled}]$.

- BvdP maximum: S = 65.815 ± 2.472.
- HR: S = 20.509 ± 0.710 (rectangular, τ₁ = 1, Δ = 5) and 24.821 ± 0.900 (charge-balanced, τ₁ = 1, τ₂ = 5, Δ = 8).
- IJCAI 2020 reports S ≈ 33 for BvdP with its own env [P, arXiv:2002.10948].

**Episode length:** NOT FOUND in the paper. Code: see below.

### 3.7 What the official code actually does (cviaai/RL-DBS) [C]

These points **differ from the paper** and matter for reproduction.

| Item | Code value | File |
|---|---|---|
| BvdP RHS | `ydot[x]= x - x^3/3 - y + I + epsilon*mf; ydot[y]=0.1*(x-0.8*y+0.7)` (identical to Eq. 1) | `source_for_build_files/gfg.c` |
| N, ε, σ_I | 1000, 0.03, `frrms`=0.1; `I[i]=0.6+frrms*gasdev(&iseed1)` | gfg.c `init` |
| Seed | `iseed1=-51` reset on every `init` → the same I_k and the same initial conditions on every reset | gfg.c |
| Initial conditions | uniform in [−1, 1] for all x, y (`2*ran1-1`); the transient `rk(...,ntrans=25000)` is commented out | gfg.c |
| Integrator | classical RK4 (Numerical Recipes `rk`), `tstep=0.2`, one RK4 step per env step | gfg.c, nrlib.cxx |
| **How the action enters** | `Pertrubation`: instantaneous kick **x_k += a for all k**, then one RK4 step. Applied **every** env step (Δ = 1 step, no pulse width) | gfg.c, `gym_oscillator/envs/osc_env.py::step` |
| Action space | `Box(-1, 1)` | osc_env.py |
| **Observation** | last `len_state=250` values of the **Y** mean field (`self.y_state`), not X and not M = 160 | osc_env.py |
| Reward | `-(x - mean(x_state))**2 - 2*abs(a)`, where `x_state` (window 250) already includes the current x | osc_env.py |
| Episode | `ep_length=10000` steps; reset runs 250 zero-action warm-up steps | osc_env.py |
| Training | `PPO2(MlpPolicy, SubprocVecEnv x8)`, `time_steps=int(10e6)` (default PPO2 hyperparameters, which equal the paper's list) | `Baseline model.ipynb` |
| Evaluation | 25 000 steps with a = 0, then 25 000 controlled, then 5 000 relaxation. `S = std(x[5000:25000]) / std(x[30000:45000])` | `Baseline model.ipynb` |
| Bursting (HR) env | defaults: N = 1000, ε = 0.2, frrms = 0.02, `len_state=150`, `ep_length=5000`, action `Box(-0.5, 0.5)`, kick on x. Reward `-2*(x+0.4)**2 - 0.5*abs(a)` (differs from paper Eq. 6). Notebook uses `PPO2(..., n_steps=1)` with 16 envs | `bursting/gym_oscillator/envs/osc_env.py`, `bursting/Bursting.ipynb` |
| HR source code | **not in repo**; only the compiled `_oscillator_cpp.so` (contains the constants 0.006 and 1.56, consistent with Eq. 2). dt NOT FOUND in code | `bursting/` |
| Charge-balance env | `integration_step=0.02`, `init_time=5000`, action `Box(-200, 200)`, reward β = 1e-2, `ep_length=100000`. Its C source is not in the repo | `ChargeBalance/gym_oscillator/envs/osc_env.py` |

Kick versus current: a kick Δx = A is equivalent to a rectangular current of amplitude A/δ lasting one step δ. Pick one convention and document it.

### 3.8 Simulator spec (Krylov defaults)

```yaml
bvdp_ensemble:            # [P] Eq.1 unless noted
  N: 1000
  eps: 0.03               # 0.02 = chaotic collective mode
  I_k: "Normal(mean=0.6, sd=0.1)"
  rhs: "x' = x - x^3/3 - y + I_k + eps*X + C(t);  y' = 0.1*(x - 0.8*y + 0.7)"
  integrator: RK4
  dt: 0.2
  init: "x,y ~ U(-1,1)"   # [C]; paper silent
  noise: none
  fixed_point_ref: {X0: -0.27, Y0: 0.55}
hr_ensemble:              # [P] Eq.2
  N: 5000                 # code default 1000
  eps: 0.2
  I_k: "Normal(mean=3.0, sd=0.02)"
  rhs: "x' = 3x^2 - x^3 + y - z + I_k + eps*X + C;  y' = 1 - 5x^2 - y;  z' = 0.006*(4*(x+1.56) - z)"
  integrator: RK4
  dt: 0.1
  noise: none
krylov_rl:
  observation: "last M=160 samples of X (paper)   | code: last 250 samples of Y"
  action: "A_n in [-1,1], pulse every Delta steps, width tau1 (rect) or tau1/tau2 (charge-balanced) | code: kick x+=a every step"
  pulses_bvdp: {rect: {tau1: 1, Delta: 5}, cb: {tau1: 1, tau2: 2, Delta: 2}}
  pulses_hr:   {rect: {tau1: 1, Delta: 5}, cb: {tau1: 1, tau2: 5, Delta: 8}}
  reward_bvdp: "-(X(t_n) - mean(X_state))^2 - 2*|A_n|"
  reward_hr:   "-2*(X(t_n) - mean(X_state))^2 - 0.01*|A_n|"
  ppo: {gamma: 0.99, n_steps: 128, ent_coef: 0.01, lr: 2.5e-4, vf_coef: 0.5, max_grad_norm: 0.5,
        lam: 0.95, nminibatches: 4, noptepochs: 4, cliprange: 0.2, net: "2x64 tanh", total_steps: 1.0e7}
  episode_length: "NOT FOUND in paper; code 10000 (BvdP), 5000 (HR)"
  metric: "S = std(X_uncontrolled)/std(X_controlled); targets BvdP ~66, HR ~20.5 (rect)"
```

---

## 4. Ott–Antonsen reduction with forcing, and noise

### 4.1 Ott & Antonsen 2008 [P, arXiv:0806.0004, Sec. IV.b, Eqs. (2), (13), (14)]

Forced Kuramoto model (Eq. 2):

$$\dot\theta_i=\omega_i+\frac KN\sum_j\sin(\theta_j-\theta_i)+\Lambda\sin(\Omega t-\theta_i),\qquad r=N^{-1}\sum_j e^{i\theta_j}$$

Continuity equation in the frame rotating at Ω (Eq. 13):

$$\partial_t f+\partial_\theta\Big\{f\Big[(\omega-\Omega)+\tfrac{1}{2i}(Kr+\Lambda)e^{-i\theta}-\tfrac{1}{2i}(Kr+\Lambda)^*e^{i\theta}\Big]\Big\}=0$$

For a Lorentzian $g(\omega)=(\Delta/\pi)[(\omega-\omega_0)^2+\Delta^2]^{-1}$, with Δ = 1 (Eq. 14):

$$\frac{dr}{dt}+\tfrac12\{(Kr+\Lambda)^*r^2-(Kr+\Lambda)\}+[1+i(\Omega-\omega_0)]r=0$$

The paper also covers delay: replace $Kr+\Lambda$ by $Ke^{-i\Omega\tau}r(t-\tau)+\Lambda$ (Sec. IV.d, Eq. 19).

**General forcing H (confirmed).** The bracket in Eq. 13 equals $\mathrm{Im}(He^{-i\theta})$ with $H=Kr+\Lambda$. So for

$$\dot\phi=\omega+\mathrm{Im}\big(H e^{-i\phi}\big),\quad \omega\sim\text{Lorentz}(\omega_0,\Delta)$$

Eq. 14 (lab frame, general Δ) gives

$$\boxed{\dot z=(i\omega_0-\Delta)z+\tfrac12\big(H-\overline H z^2\big)}$$

This agrees with Tyulkina et al. Eq. (OA): $\dot Z_1=(i\Omega_0-\gamma)Z_1+h-h^*Z_1^2$, where their forcing is written $\mathrm{Im}(2h\,e^{-i\varphi})$, i.e. $H=2h$.

For the Kuramoto model, $H=Kz$, and an additive external drive adds to H.

### 4.2 White phase noise [P, Tyulkina, Goldobin, Klimenko & Pikovsky, PRL 120, 264101 (2018), arXiv:1804.05326]

Model (Eq. 1):

$$\dot\varphi_k=\Omega+\mathrm{Im}(2h e^{-i\varphi_k})+\sigma\xi_k(t),\qquad \langle\xi_k(t)\xi_m(t')\rangle=2\delta_{km}\delta(t-t')$$

The Fokker–Planck diffusion coefficient is therefore $D=\sigma^2$ (Eq. 2: $\dots=\sigma^2\partial^2_\varphi w$).

Order parameters for a Lorentzian of half-width γ (Eq. 4):

$$\dot Z_j=j(i\Omega_0-\gamma)Z_j+jhZ_{j-1}-jh^*Z_{j+1}-\sigma^2j^2Z_j$$

**Simplest closure** (all circular cumulants beyond the first set to zero; text after Eq. eq:Kss):

$$\dot Z=(i\Omega_0-\gamma)Z+h-h^*Z^2-\sigma^2Z$$

That is, **Δ → Δ + D with D = σ²**. The error is O(σ²). For the Kuramoto model this gives $|Z|^2=(\varepsilon-2\gamma-2\sigma^2)/\varepsilon$ and threshold $\varepsilon_c=2(\gamma+\sigma^2)$, with $h=\varepsilon Z/2$.

**Two-cumulant closure, accuracy O(σ⁴)** (Eq. eq2c):

$$\dot Z=(i\Omega_0-\gamma)Z+h-h^*Z^2-\sigma^2Z-h^*\kappa,\qquad \dot\kappa=2(i\Omega_0-\gamma)\kappa-4h^*Z\kappa-\sigma^2(4\kappa+2Z^2),\qquad \kappa=Z_2-Z_1^2$$

### 4.3 Simulator spec (mean-field phase model)

```yaml
oa_phase_model:
  micro: "phi_k' = w_k + Im(H e^{-i phi_k}) + sigma*xi_k,  <xi xi> = 2 delta  (D = sigma^2)"
  w_k: "Lorentzian(w0, Delta)"
  H: "K_c * z  (+ stimulation term; PHT coupling form NOT FOUND)"
  reduced_noiseless: "z' = (i w0 - Delta) z + (H - conj(H) z^2)/2"                  # OA Eq.14
  reduced_noise_simple: "z' = (i w0 - Delta - D) z + (H - conj(H) z^2)/2"           # Tyulkina, error O(D)
  reduced_noise_2cum: "Tyulkina Eq.(eq2c) with h = H/2"                             # error O(D^2)
  kuramoto_threshold: "K_c,crit = 2*(Delta + D)"
```

---

## Addendum (2026-12-14): verified from full text (user-supplied PDFs)

### Popovych, Hauptmann & Tass, PRL 94, 164102 (2005)

- **Model, Eq. (1):** Ż_j = (a_j + iω_j − |Z_j|²) Z_j + C Z̄(t). Here Z̄ = N⁻¹ Σ Z_j is the mean field and the coupling is *not* diffusive. a_j = 1, C = 1. ω_j is Gaussian with mean ω̄ = 2π/5 = 1.2566 (T = 5) and σ = 0.1. N = 100, with N = 900 for comparison. Coupling is switched on at t = 250 and stimulation at t = 400.
- **Individual stimulation, Eq. (2):** S_j = K Z̄(t) Z_j(t) Z_j*(t − τ). Example: K = 3, τ = 7.5.
- **Global stimulation, Eq. (3):** S(t) = K Z̄²(t) Z̄*(t − τ), added to the right-hand side of every oscillator. Example: K = 150, τ = 5 = T. The mean field is reduced about 14-fold and |S| stays of the order of the mean field.
- **Phase form, Eq. (4):** ψ̇_j = ω_j + C R sin(Θ − ψ_j) + K R²(t) R(t−τ) sin(2Θ(t) − Θ(t−τ) − ψ_j). This is exactly Im[(C Z + S) e^{−iψ_j}], which is our `H_u = S` convention in `systems.py`.
- **Mean-field model, Eq. (5):** Ẇ = (C/2)(1 − |W|²) W + iω̄W + (K/2) W² W*(t − τ). This is phenomenological, not an exact reduction.
  - The paper states that **W = 0 is unstable for C > 0 (eigenvalue C/2)**. The cubic term only suppresses the amplitude.
  - Eq. (6): Ω = ω̄ + K C sin(Ωτ)/(2C − 2K cos(Ωτ)) and R² = C/(C − K cos(Ωτ)).
  - Eq. (7): R ~ |K|^{-1/2} and |S| ~ |K|^{-1/2}.
  - The optimum is Ω = ω̄ with R² = C/(C + |K|), at τ = T/2, 3T/2, … for K > 0 and τ = T, 2T, … for K < 0.
  - At τ = T a pitchfork occurs at K_pf = 2C/(Cτ + 2), creating multistable frequencies Ω₁,₂.
- **Order parameter:** ⟨R⟩ = ⟨|N⁻¹ Σ Z_j/|Z_j||⟩, i.e. phase-based. This matches our `StuartLandau.order_parameter`.
- **Presets:** `pht2005_sl` and `pht2005_phase`.

### Rosenblum & Pikovsky, PRL 92, 114102 (2004)

- **HR ensemble, Eq. (1):**
  - ẋ_i = y_i − x_i³ + 3x_i² − z_i + 3 + εX + ε_f X(t − τ)
  - ẏ_i = 1 − 5x_i² − y_i
  - ż_i = 0.006[4(x_i + 1.56) − z_i]
  - Parameters: N = 2000 *identical* neurons in chaotic bursting, ε = ε_f = 0.08, τ = 147 ≈ T/2.
  - Feedback is **direct**: ε_f X(t − τ), with no difference term.
  - Preset: `rp2004_hr`.
- **Rössler ensemble, Eq. (2):** ẋ = −ω_i y − z + εX, ẏ = ω_i x + a y + ε_f X(t − τ), ż = 0.4 + z(x − 8.5).
  - The feedback enters the **y** equation.
  - a = 0.15, ω_i ~ N(1, 0.02²), N = 2000, ε_cr ≈ 0.05, T ≈ 6.
  - Fig. 2: ε = 0.03 (enhancement) and ε = 0.1 (suppression).
- **Measures:** enhancement E = (Var X_f / Var X)^{1/2} and suppression S = (Var X / Var X_f)^{1/2}. The maximal suppression scales as S ~ √N (Fig. 3b).
- **Differential versus direct feedback (Eq. 3, Rulkov maps):** the differential form is ε_f X(t−τ) − ε_f′ X(t) with ε_f′ = ε_f, i.e. Pyragas. It is non-invasive as N → ∞, whereas the direct form generally is not, because ⟨X⟩ ≠ 0.
- **Theory, Eq. (4–5):** phase model with coupling h and feedback f(φ_j(t−τ) − φ_i), noise D.
  - With Lorentzian g(ω), each Fourier mode decouples:
    λ_k + k²D + γ + ik ω̃ + ik(εH_k* + ε_f F_k* e^{−λ_k τ}) = 0, where ω̃ = ω₀ + εH₀ + ε_f F₀.
  - The k = 1 mode is our OA characteristic equation, with Δ → γ + D.
  - Fig. 4 uses h = sin, f = cos, ε/ω₀ = 0.1.
  - The synchronous state is also analysed, through homogeneous and "evaporation" instabilities (Eqs. 6–8). This gives the "strong control" regions, where incoherence is stable *and* sync is unstable.

### Still missing

- Rosenblum–Pikovsky PRE 70, 041904 (2004): the BvdP/FitzHugh–Nagumo ensemble parameters used there.
- Popovych–Hauptmann–Tass, Biol. Cybern. 95, 69 (2006).
