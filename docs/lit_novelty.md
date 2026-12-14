# Literature and novelty check: gradient-trained neural delayed-feedback desynchronization

Date of check: 2026-12-14. Method: web search (standard and extended) plus fetching arXiv abstract and HTML pages.

**Verification legend**
- **[V]**: I saw the bibliographic record and DOI/arXiv ID myself, either on an arXiv page I fetched or in search results that showed the record.
- **[V-snippet]**: the paper exists, but the specific *content claim* comes from search-engine snippets or abstracts, not from the full text.
- **[UNVERIFIED]**: I could not confirm it.

The session's network blocked direct fetches of APS, Springer, PMC, OSTI, Scholarpedia, core.ac.uk and Crossref. Only arXiv could be fetched. So the content of non-arXiv papers comes from abstracts and snippets.

---

## 0. Executive summary

- **No paper was found that trains a neural-network delayed-feedback controller u = f_phi(X(t), X(t - tau_1), ..., X(t - tau_m)) with learnable delays by backpropagating through a DDE simulator to desynchronize an oscillator ensemble from the mean field.** The closest pieces are spread across separate papers:
  - Krylov–Dylov–Rosenblum (2020) used an RL neural-network policy acting on a window of 160 past mean-field samples. In effect that is a fixed-delay-line neural feedback, trained by PPO rather than by gradient through the dynamics, with no interpretation of the policy.
  - Böttcher et al. (2022) and Asikis et al. (2022) trained neural-network controllers by differentiating through ODE solvers, including on Kuramoto oscillators. Their target was synchronization or target states, without delays and with full-state observation.
  - Oprea et al. (2023) and Monsel et al. (2023/24) learned delays by gradient descent, but for system identification, not control.
  - V. Pyragas and K. Pyragas (2011) adapted the Pyragas delay by gradient descent on control power in single chaotic systems, and Novičenko (2020) commented on the gradient.
- **The OA argument (point c) is largely anticipated:**
  - Goldobin & Pikovsky (2006) report, from a weakly nonlinear theory of the Kuramoto transition, that purely nonlinear delayed coupling does not shift the transition point and only changes the collective amplitude. Linear delayed feedback does shift it.
  - Ozawa & Kori (2021, PRE) state explicitly that making the feedback nonlinear in R "will not change the linear stability of the asynchronous state".
  - The R ∝ |K|^(-1/2) decay of the order parameter (and of the stimulation amplitude) under PHT nonlinear delayed feedback was reported by the Popovych/Hauptmann/Tass line. It is summarized on Scholarpedia [V-snippet].
  - What may still be new: an explicit **OA-based** derivation for PHT feedback, giving the prefactor and delay dependence of R\*, the stability and existence conditions of the R\* state, and finite-N corrections. Treat this as a "clean re-derivation plus extension", not a discovery.
- **The finite-N analytic Pareto front (point d) appears open.** Finite-size fluctuation theory exists: Daido; Omel'chenko & Gottwald (2025). Linear delayed-feedback theory exists: Rosenblum & Pikovsky (2004). I found no paper that combines them into an excess-<R^2> vs <u^2> trade-off curve for linear delayed mean-field feedback.
- **Symbolic distillation (point b) is new in this context, but methodologically incremental.** PySR distillation of neural policies exists in general ML. Genetic-programming symbolic control of oscillator synchronization exists: Gout et al. 2018, Nonlinear Dynamics.

---

## 1. Closest prior work, ranked by closeness

### Tier A: most threatening

**A1. Krylov, Dylov, Rosenblum (2020). "Reinforcement learning for suppression of collective activity in oscillatory ensembles." *Chaos* 30, 033126.** DOI 10.1063/1.5128909; arXiv:1909.12154 [V]
- **What they did:**
  - Bonhoeffer–van der Pol and Hindmarsh–Rose globally coupled ensembles.
  - The agent observes **only the mean field X(t)**. Its state is the last M = 160 samples of X, about one period.
  - PPO actor-critic neural networks output pulse amplitudes, either rectangular or charge-balanced.
  - The reward is -(X - <X>)^2 - c|A|.
  - The suppression factor is "same order of magnitude" as feedback methods, with differences near the finite-size limit.
  - The policy is not interpreted (I checked the arXiv HTML).
- **Difference from our project:**
  - Model-free RL rather than backprop through a differentiable DDE.
  - A fixed dense delay line rather than a few learned delays.
  - Pulsatile actions.
  - No symbolic distillation, no OA/stability analysis, no Kuramoto/OA benchmark.
  - Our objective <R^2> + lambda <u^2> is analogous to their reward. **This is the main baseline, and the paper reviewers will cite.**
- **Follow-ups [V]:**
  - Krylov, Tachet des Combes, Laroche, Rosenblum, Dylov, "Reinforcement Learning Framework for Deep Brain Stimulation Study", IJCAI 2020, arXiv:2002.10948. A gym environment and multi-agent PPO.
  - Code: https://github.com/cviaai/RL-DBS
  - Agarwal & Rathore, "Novel RL algorithm for suppressing synchronization in closed-loop DBS" (TD3), IEEE NER 2023, arXiv:2212.13260.
  - Cho, Huang, Chen, Lin, "Closed-Loop DBS With Reinforcement Learning and Neural Simulation", IEEE TNSRE 32, 3615 (2024), DOI 10.1109/TNSRE.2024.3465243. This one uses a basal-ganglia-thalamic model, not an oscillator ensemble.
  - Mitchell & Petzold, "Control of neural systems at multiple scales using model-free, deep reinforcement learning", Sci. Rep. 8, 10721 (2018), DOI 10.1038/s41598-018-29134-x. Uses DDPG; the goal is synchrony *induction*.
  - None of these uses differentiable simulation, learned delays or symbolic distillation.

**A2. Popovych, Hauptmann, Tass (2005). "Effective desynchronization by nonlinear delayed feedback." *PRL* 94, 164102.** DOI 10.1103/PhysRevLett.94.164102 [V]
- **What they did:**
  - Kuramoto and other ensembles with stimulation by a nonlinear function of the measured mean field and its delayed value, the PHT law S ~ K Z^2(t) Z\*(t - tau).
  - "Demand-controlled", calibration-free and robust desynchronization.
  - The order parameter and the stimulation amplitude decay as a power law with K. Scholarpedia's summary gives **R ~ |K|^(-1/2)** and |S| ~ |K|^(-1/2) at fixed delay [V-snippet; I could not open the PRL or Scholarpedia text].
- **Difference:** a hand-designed fixed cubic form and a single delay. No learning, no OA analysis. Their power-law observation pre-empts the "R\* ~ k^(-1/2)" scaling claim.
- **Follow-ups [V, content V-snippet]:**
  - Popovych, Hauptmann, Tass, "Control of neuronal synchrony by nonlinear delayed feedback", *Biol. Cybern.* 95, 69–85 (2006), DOI 10.1007/s00422-006-0066-8. The feedback restores natural frequencies and is robust to parameters.
  - Popovych, Hauptmann, Tass, "Desynchronization and decoupling of interacting oscillators by nonlinear delayed feedback", *Int. J. Bifurc. Chaos* 16(7), 1977–1987 (2006), DOI 10.1142/S0218127406015830.
  - Popovych, Hauptmann, Tass, "Impact of nonlinear delayed feedback on synchronized oscillators", *J. Biol. Phys.* 34, 267–279 (2008), DOI 10.1007/s10867-008-9068-1. Twofold effect: synchronizing at intermediate K, desynchronizing at large K.
    - One search summary claimed this paper says the zero mean-field fixed point stays unstable and residual synchrony persists [UNVERIFIED: synthesized snippet; check the full text, PMC2585627].
  - "Twofold impact of delayed feedback on coupled oscillators", *IJBC* (2007), DOI 10.1142/S0218127407018592 [V record; authors not confirmed].
  - Hauptmann, Popovych, Tass, multisite delayed feedback (2005), dblp record journals/bc/HauptmannPT05 [V record].
  - Popovych, Lysyansky, Rosenblum, Pikovsky, Tass, "Pulsatile desynchronizing delayed feedback for closed-loop DBS", *PLoS ONE* 12, e0173363 (2017), DOI 10.1371/journal.pone.0173363.
  - Popovych, Lysyansky, Tass, "Closed-loop DBS by pulsatile delayed feedback with increased gap between pulse phases", *Sci. Rep.* 7, 1033 (2017), DOI 10.1038/s41598-017-01067-x. Reports <R> ~ K^gamma power laws, with gamma ≈ -1/3 to -1 for the pulsatile variants [V-snippet].
  - Popovych & Tass, "Multisite delayed feedback for electrical brain stimulation", *Front. Physiol.* 9, 46 (2018), DOI 10.3389/fphys.2018.00046.
  - Critiques of the delayed-feedback approach (it can *synchronize* in intermittent, PD-like regimes):
    - Dovzhenok, Park, Worth, Rubchinsky, "Failure of delayed feedback DBS for intermittent pathological synchronization in Parkinson's disease", *PLoS ONE* (2013), PMC3585780 [V record].
    - "Synchronizing and desynchronizing effects of nonlinear delayed feedback DBS in Parkinson's disease", PMC3403602 [V record].

**A3. Goldobin & Pikovsky (2006). "Effects of delayed feedback on Kuramoto transition." *Prog. Theor. Phys. Suppl.* 161, 43–52.** [V record via OSTI/ETDEWEB 20776006 and the Pikovsky group PDF; content V-snippet]
- **What they did:** a weakly nonlinear theory of the Kuramoto transition with delayed global feedback terms.
  - **Linear delayed feedback shifts the transition point** and changes the nonlinear coefficients.
  - **Purely nonlinear delayed coupling does not shift the transition point**; it only increases or decreases the collective amplitude.
  - Strong feedback can make the transition subcritical.
- **Difference:** a weakly nonlinear (amplitude-equation) analysis rather than OA, and no gain-scaling of the residual. **This is the main threat to novelty point (c).**

**A4. Ozawa & Kori (2021). "Feedback-induced desynchronization and oscillation quenching in a population of globally coupled oscillators." *PRE* 103, 062217.** DOI 10.1103/PhysRevE.103.062217; arXiv:2102.04116 [V; HTML read]
- **What they did:**
  - Sakaguchi–Kuramoto model with Lorentzian frequencies and *instantaneous linear* mean-field feedback E sin(theta_i) R cos(Theta - delta).
  - OA reduction with full phase diagrams: asynchrony, oscillation death, bistability.
  - Design of minimal-strength feedback.
- **Key quote (Sec. VI):** "A natural extension is to make the feedback function F nonlinear in R. Although it will not change the linear stability of the asynchronous state, it may alter the stability and the existence of other states in addition to the amplitude of the collective oscillation [42 = Goldobin & Pikovsky 2006]."
- **Difference:** they give no delay, no learning and no scaling derivation. However, the qualitative statement of our point (c) is explicitly in print.

**A5. Böttcher, Antulov-Fantulin, Asikis (2022). "AI Pontryagin or how artificial neural networks learn to control dynamical systems." *Nat. Commun.* 13, 333.** DOI 10.1038/s41467-021-27590-0 [V]
- Also: **Asikis, Böttcher, Antulov-Fantulin (2022). "Neural ordinary differential equation control of dynamics on graphs." *Phys. Rev. Research* 4, 013221.** DOI 10.1103/PhysRevResearch.4.013221; arXiv:2006.09773 [V]
- **What they did:** neural-network controllers trained by backpropagating through ODE solvers (neural-ODE control). Kuramoto oscillators on graphs are driven to synchrony, and the learned controls are near energy-optimal.
- **Difference:** they target sync rather than desync, use full-state, delay-free inputs, and do no stability theory or symbolic distillation. They set the methodological precedent for "differentiable-simulator-trained neural controller".

### Tier B: classical baselines we compare against (must cite)

**B1. Pyragas (1992). "Continuous control of chaos by self-controlling feedback." *Phys. Lett. A* 170, 421–428.** DOI 10.1016/0375-9601(92)90745-8 [V]
- The original delayed feedback control u = K[x(t - tau) - x(t)], used to stabilize unstable periodic orbits.

**B2. Rosenblum & Pikovsky (2004a). "Controlling synchronization in an ensemble of globally coupled oscillators." *PRL* 92, 114102.** DOI 10.1103/PhysRevLett.92.114102; PubMed 15089140 [V]
- Delayed mean-field feedback can enhance or suppress synchrony. Tested on oscillators and maps, including Hindmarsh–Rose and Rulkov neurons.

**B3. Rosenblum & Pikovsky (2004b). "Delayed feedback control of collective synchrony: An approach to suppression of pathological brain rhythms." *PRE* 70, 041904.** DOI 10.1103/PhysRevE.70.041904 [V]
- Linear delayed mean-field (LFP-like) feedback. The theory treats the synchronization transition as a Hopf bifurcation of the mean field.
- **Difference:** a linear law with a single delay, tuned by hand or analytically; we generalize it.

**B4. Tukhlina, Rosenblum, Pikovsky, Kurths (2007). "Feedback suppression of neural synchrony by vanishing stimulation." *PRE* 75, 011918.**
- [V record; one citing list gives "011019", but the DOI search result showed 10.1103/PhysRevE.75.011918.]
- A passive-oscillator (filter) feedback whose stimulation vanishes to noise level after suppression.

**B5. Montaseri, Yazdanpanah, Pikovsky, Rosenblum (2013). "Synchrony suppression in ensembles of coupled oscillators via adaptive vanishing feedback." *Chaos* 23, 033122.**
- arXiv:1305.4405 [V arXiv; Chaos volume/article number UNVERIFIED]
- Adaptive gain tuning without a microscopic model, plus stability analysis.

**B6. Rosenblum (2020). "Controlling collective synchrony in oscillatory ensembles by precisely timed pulses." *Chaos* 30, 093131.** DOI 10.1063/5.0019823; arXiv:2006.14355 [V]
- Pulses delivered at the most sensitive phase of the collective mode, estimated online. Strong suppression with one or two pulses per cycle.
- **Related [V]:**
  - Rosenblum, "Feedback control of collective dynamics in an oscillator population with time-dependent connectivity", *Front. Netw. Physiol.* 4, 1358146 (2024), DOI 10.3389/fnetp.2024.1358146.
  - Mau & Rosenblum, "Desynchronizing two oscillators while stimulating and observing only one", *Chaos* 33, 073112 (2023), DOI 10.1063/5.0142067.

**B7. Tass (2003). "A model of desynchronizing deep brain stimulation with a demand-controlled coordinated reset of neural subpopulations." *Biol. Cybern.* 89, 81–88.** DOI 10.1007/s00422-003-0425-7 [V]
- Open-loop or demand-controlled multisite coordinated reset.

**B8. Wilson & Moehlis (2014). "Optimal chaotic desynchronization for neural populations." *SIAM J. Appl. Dyn. Syst.* 13, 276–305** [V record]
- Energy-optimal stimulus maximizing the Lyapunov exponent, via phase reduction.
- **Related [V]:**
  - Wilson & Moehlis, "Recent advances in the analysis and control of large populations of neural oscillators", *Annu. Rev. Control* 54, 327–351 (2022), DOI 10.1016/j.arcontrol.2022.05.002.
  - Moehlis, Zimet, Rajabi, "Nearly optimal chaotic desynchronization of neural oscillators", arXiv:2509.19531 (2025).
  - Rajabi, Gibou, Moehlis, "Beyond phase reduction: amplitude collapse in optimal control of coupled oscillators", arXiv:2609.16449 (CDC 2026). An HJB solution, which notes that gradient-based optimizers miss amplitude-collapse optima. **This is relevant as a caution for our gradient training.**

**B9. Franci, Chaillet, Panteley, Lamnabhi-Lagarrigue (2012). "Desynchronization and inhibition of Kuramoto oscillators by scalar mean-field feedback." *Math. Control Signals Syst.***
- HAL hal-00782002 [V record; MCSS volume/DOI UNVERIFIED]
- Proportional (non-delayed) mean-field feedback either inhibits or desynchronizes, depending on the natural frequencies.

### Tier C: OA / mean-field analyses of feedback control (relevant to points c and d)

**C1. Métivier & Gupta (2020). "Bifurcations in the time-delayed Kuramoto model of coupled oscillators: exact results." *J. Stat. Phys.*** DOI 10.1007/s10955-019-02299-z; arXiv:1808.10436 [V]
- Exact incoherence stability boundaries for a delayed mean field, from the kinetic equation and the OA equation for a Lorentzian distribution.
- The stability machinery for our linear-part analysis is the same as theirs.

**C2. Fujii, Moriamé, Lucas, Nakao, Carletti (2026). "Higher-order interactions for controlling time-delayed Kuramoto model."** arXiv:2607.10759 [V; HTML read]
- Uses *instantaneous* linear feedback u = C R cos Psi and nonlinear feedback u = C R(R - E) cos Psi on an OA plus averaging reduction.
- The stability of R = 0 depends on C·E, i.e. on the **linear part** of the nonlinear law. Nonlinear feedback stabilizes arbitrary intermediate R levels, which linear feedback cannot.
- Consistent with, and partially overlapping, our point (c). It has no delays in the control and no Popovych citation.

**C3. Pyragienė & Pyragas (2023). "Desynchronization of large-scale neural networks by stabilizing unknown unstable incoherent equilibrium states."** arXiv:2310.12157 [V; journal version UNVERIFIED]
- A first-order dynamic (washout-filter) controller stabilizes the incoherent equilibrium of QIF networks, using the exact Montbrió–Pazó–Roxin (OA/Lorentzian) mean-field reduction. Also covers Hindmarsh–Rose networks.
- This is the closest "exact mean-field analysis of mean-field-feedback desynchronization" in the Pyragas line.
- **Related [V]:**
  - Pyragas, Fedaravičius, Pyragienė, "Suppression of synchronous spiking in two interacting populations of E/I QIF neurons", *PRE* 104, 014203 (2021), arXiv:2103.00867. Uses high-frequency stimulation, not feedback.
  - Ratas & Pyragas: QIF networks with delays, *PRE* 98, 052224 (2018), and act-and-wait control of synchrony (*PRE* 2014). Both [V-snippet; seen only in citing reference lists; DOIs UNVERIFIED].
- I did **not** find a Ratas–Pyragas or Pyragas–Novičenko paper that applies **Pyragas-type time-delayed feedback inside the MPR/OA mean-field equations** for desynchronization [not found].

**C4. Novičenko (2015). "Delayed feedback control of synchronization in weakly coupled oscillator networks." *PRE* 92, 022919.** DOI 10.1103/PhysRevE.92.022919; arXiv:1504.07521 [V]
- Phase-reduction theory of delayed feedback modifying effective couplings, with a critical gain. Can disrupt synchrony in synchronized networks.
- **Related:**
  - Novičenko, "Comment on 'Adaptive modification of the delayed feedback control algorithm with a continuously varying time delay'", arXiv:2003.01596 [V].
  - The original paper it comments on: Phys. Lett. A (2011), DOI 10.1016/j.physleta.2011.08.072 [V DOI; the authors, V. Pyragas & K. Pyragas, are UNVERIFIED].
  - The delay is adapted by **gradient descent** on control power.
  - **This is the closest precedent for "learning the delay by gradient descent" in a control setting.**

**C5. Kobayashi & Kori (2009). "Design principle of multi-cluster and desynchronized states in oscillatory media via nonlinear global feedback." *New J. Phys.* 11, 033018.** arXiv:0902.3524 [V arXiv]
- Analytic design of *nonlinear* global feedback functions that produce clusters or desynchrony. A model-based inverse design, not learned.
- **Related:**
  - Kiss, Rusin, Kori, Hudson, *Science* 2007, "Engineering complex dynamical structures" [cited; UNVERIFIED by me].
  - Kori et al., *Chaos* 2008, synchronization engineering [cited; UNVERIFIED by me].

**C6. Takemoto (2026). "Analytical foundation for adversarial synchronization control in oscillator networks." *Chaos* 36, 073138.** arXiv:2605.14492 [V]
- OA theory of *gradient-based* small kicks that enhance or suppress Kuramoto synchrony. Suppression relies on finite-N noise escape.
- **Relevant to our "differentiable control + OA" framing.**

**C7. Finite-size fluctuations (for point d):**
- Omel'chenko & Gottwald, "Mean-field approach to finite-size fluctuations in the Kuramoto–Sakaguchi model", arXiv:2511.03700 (2025/26) [V].
  - Explicit covariance and variance of order-parameter fluctuations in the sub- and supercritical regimes.
  - Builds on Daido's linear-fluctuation theory: Daido, J. Stat. Phys. 1990 [UNVERIFIED, cited therein].
- I found no work that computes order-parameter fluctuation spectra under linear delayed feedback and derives a <R^2> vs <u^2> trade-off.

### Tier D: learning delays, differentiable DDEs, symbolic control

**D1. Neural DDEs and learned delays [V]:**
- Zhu, Guo, Lin, "Neural Delay Differential Equations", ICLR 2021, arXiv:2102.10801. Adjoint for DDEs with **fixed** delays.
- Oprea, Walth, Stephany, Torres Nothaft, Rodriguez-Gonzalez, Clark, "Learning the delay using neural delay differential equations", arXiv:2304.01329 (2023). Learns **tau** jointly by adjoint, for system identification.
- Monsel, Semeraro, Mathelin, Charpiat, "Time and state dependent neural delay differential equations", arXiv:2306.14545, PMLR v255 (2024).
- Ji et al., PMLR vol. 144 (L4DC 2021). A delay-learning algorithm for time-delay neural networks via mini-batch gradient descent [V-snippet; title and authors not fully confirmed].
- None of these does control.

**D2. Differentiable DDE solvers:**
- **torchdde**, PyTorch, constant delays, RK solvers, adjoint: https://pypi.org/project/torchdde, docs https://thibmonsel.github.io/torchdde [V].
- **DelayDiffEq.jl + SciMLSensitivity**, Julia: method of steps with reverse-mode AD. Tutorial at https://docs.sciml.ai/SciMLSensitivity/dev/examples/dde/delay_diffeq/ [V]. The paper is arXiv:2208.12879 [V].
- **diffrax** (JAX) has no documented native DDE solver. There is a GitHub issue at https://www.github.com/patrick-kidger/diffrax/issues/406 [V link; issue content UNVERIFIED].
- A hand-written fixed-step ring-buffer simulator in PyTorch/JAX, as in our project, is standard practice. Gradients with respect to tau require interpolation of the history; Oprea et al. discuss this.

**D3. Symbolic regression for oscillator control [V]:**
- Gout, Quade, Shafi, Niven, Abel, "Synchronization control of oscillator networks using symbolic regression", *Nonlinear Dyn.* 91, 1001–1021 (2018), DOI 10.1007/s11071-017-3925-z; arXiv:1612.05276. Genetic programming learns symbolic control laws directly, not by distillation.
- Follow-up: "Explainable machine learning control – robust control and stability analysis", arXiv:2001.10056.
- Generic distillation of neural controllers:
  - "Worrisome properties of neural network controllers and their symbolic representations", arXiv:2307.15456. Distills TD3 policies with PySR and warns that the distilled policies can be fragile.
  - SymTorch, arXiv:2602.21307.
- **No paper found that distills a learned desynchronizing feedback law into a closed form.**

**D4. Other neural / learned Kuramoto control [V-snippet]:**
- "Neural distributed controllers with port-Hamiltonian structures", arXiv:2403.17785. Adjoint-trained, consensus/synchronization.
- KuraNet, arXiv:2105.02838. Learns couplings to synchronize.
- A 2025 bioRxiv preprint, "Controlling neural synchrony through variance-driven ..." (10.1101/2025.10.01.679909) [content UNVERIFIED].

---

## 2. Novelty verdicts

### (a) Gradient-trained neural delayed-feedback controller with learnable delays, mean-field-only observation, for desynchronization: **MEDIUM-HIGH**
- No paper found combines all of:
  - a parametric neural nonlinear delayed-feedback law with a few explicit **learned delays**;
  - training by **backprop through a differentiable DDE simulator**;
  - the objective <R^2> + lambda <u^2>;
  - mean-field-only observation.
- Threats:
  - Krylov–Dylov–Rosenblum 2020: a neural-network policy on a mean-field history window, trained by RL. Reviewers may call ours "RL-DBS with a different optimizer".
  - Böttcher et al. 2022 and Asikis et al. 2022: differentiable neural control of Kuramoto.
  - Oprea et al. 2023: gradient-learned delays.
  - V. Pyragas & K. Pyragas 2011 and Novičenko 2020: gradient-adapted delay in delayed feedback control.
  - Popovych et al. 2005: nonlinear delayed mean-field feedback.
- **The combination is new.** Each ingredient has precedent, so the contribution must be framed around what the combination *reveals*: interpretable structure, theory and optimality, not merely "it works".

### (b) Symbolic distillation (PySR) of the learned desynchronizing law: **MEDIUM**
- No prior distillation of a desynchronizing feedback law was found.
- Threats:
  - Gout et al. 2018: symbolic control of synchronization by genetic programming.
  - Generic policy-distillation papers: arXiv:2307.15456, SymTorch.
- The novelty is application-level. It becomes strong only if the distilled law is *new and analyzable*: for example, if it reduces to "linear Pyragas/RP part + PHT-like cubic part" with learned coefficients and delays that match OA predictions.

### (c) OA argument: purely nonlinear feedback cannot linearly stabilize R = 0 above K_c = 2 Delta; residual R\* ~ k^(-1/2): **LOW**, with a narrow possibly-new remainder
- The qualitative statement is essentially in print:
  - Goldobin & Pikovsky 2006: nonlinear delayed coupling does not shift the Kuramoto transition; it only changes the amplitude.
  - Ozawa & Kori 2021: nonlinear F "will not change the linear stability of the asynchronous state".
  - Fujii et al. 2026: R = 0 stability depends on the linear coefficient of the nonlinear law.
- The k^(-1/2) scaling was reported numerically for PHT feedback (Popovych et al. 2005; Scholarpedia summary [V-snippet]).
- **Possibly new:**
  - an exact OA derivation for the PHT law (z' = (i w0 - Delta + K/2) z - (K/2)|z|^2 z - (k/2)[z^2 z\*(t - tau) - ...] style), giving the R\* prefactor, the delay-dependent existence and stability conditions (the phase of e^{-i w tau}), and when the cubic term must be "dissipative" for R\* to exist;
  - a general statement for an *arbitrary* learned law f_phi: only its Fréchet derivative at X = 0, i.e. a linear multi-delay transfer function, enters the characteristic equation;
  - finite-N consequences: at finite N, a purely nonlinear law leaves fluctuations around R ~ N^(-1/2) undamped at linear order.
- **Recommendation:** cite Goldobin & Pikovsky 2006 and Ozawa & Kori 2021 explicitly. Present this as a corollary and a tool for interpreting the learned law, not as a headline result. **Before writing, check the full text of PHT PRL 2005, Biol. Cybern. 2006 and J. Biol. Phys. 2008: they may already contain an approximate analytic derivation of R ~ K^(-1/2).**

### (d) Analytic finite-N Pareto front (excess <R^2> vs <u^2>) for linear delayed feedback from linear-response theory: **MEDIUM-HIGH**
- Nothing found that does this. The ingredients exist:
  - Daido's linear fluctuation theory and Omel'chenko & Gottwald 2025 for uncontrolled fluctuations;
  - Rosenblum & Pikovsky 2004 and Métivier & Gupta 2020 for linear delayed-feedback stability;
  - standard LQG / Wiener filtering.
- Krylov et al. 2020 only note qualitatively that the methods differ near the "finite-size fluctuation limit".
- Main risk: reviewers may see it as a straightforward application of linear-response and LQG ideas. It gains value if it serves as an **optimality bound against which the learned nonlinear controller is tested**: does the neural network beat the best linear causal law?

---

### Update after reading PHT PRL 2005 in full (2026-12-14)

- PHT 2005 itself states, from its phenomenological mean-field model (Eq. 5), that W = 0 stays unstable (eigenvalue C/2) under the cubic feedback. It derives R² = C/(C − K cos Ωτ), R ~ |K|^{-1/2}, and the optimal delays. **Claim (c) is therefore fully anticipated, including the prefactor.**
- What we can add is only the **exact** OA counterpart for Lorentzian g(ω) (`stability.oa_pht_rotating`):
  (1 − R²)(K + k R² cos Ωτ) = 2Δ and Ω = ω₀ + (k/2) R² (1 + R²) sin Ωτ, so R² ≈ (K − 2Δ)/(−k cos Ωτ) for large k.
- This matches our N = 1000 Kuramoto sweep to three digits for k = 0.4–4: for example R_sim = 0.159 against R_OA = 0.159 at k = 4. It is useful as a validated reference, not as a headline result.

## 3. Angles that would make the project clearly novel

1. **"Linear part stabilizes, nonlinear part shapes": an OA-exact theory of arbitrary learned delayed feedback, validated on the learned law.**
   - Decompose f_phi into its linearization G(s) = sum_i a_i e^{-s tau_i}, which sets incoherence stability through the OA characteristic equation lambda = i w0 - Delta + (K - G(lambda))/2, and its cubic and higher terms, which set R\*, basin size and robustness.
   - Show that gradient training rediscovers the RP and Pyragas linear core plus a PHT-like cubic correction, and that the **learned delays sit where OA theory predicts**.
   - This turns (b) and (c) from "known" into an interpretability result about learned controllers.
   - It must cite Goldobin & Pikovsky 2006 and Ozawa & Kori 2021 as the origin of the linear-stability principle.

2. **An optimal-linear finite-N bound and a "nonlinearity gain" test.**
   - Derive the analytic Pareto front for the *best causal linear filter* acting on X(t) at finite N: excess <R^2> vs <u^2> from linear response with N^(-1/2) intrinsic noise, the Wiener–Hopf/LQG optimum over all linear kernels and not only single-delay laws.
   - Then measure whether the neural nonlinear delayed controller, RL (Krylov 2020) and PHT beat it, and in which regime: large K/K_c, non-Lorentzian or bimodal g(w), Hindmarsh–Rose bursting.
   - This is a falsifiable, clean contribution that no paper found addresses. It also answers Krylov et al.'s observation about the finite-size limit.

3. **Sample-efficient, transferable, hardware-realistic learned DBS laws.**
   - Train across parameter distributions (domain randomization over K, Delta, w0 drift, N, measurement filter and delay, intermittent synchrony as in Dovzhenok et al. 2013).
   - Add charge-balanced and pulsatile output constraints (as in Popovych et al. 2017; Rosenblum 2020).
   - Show that the distilled closed-form law generalizes across models (Kuramoto → Stuart–Landau → FitzHugh–Nagumo → Hindmarsh–Rose).
   - Show it needs orders of magnitude less training than PPO, with a head-to-head comparison on the RL-DBS gym (github.com/cviaai/RL-DBS).
   - Address the gradient-optimizer pitfall noted by Rajabi–Gibou–Moehlis 2026 and Novičenko 2020: wrong-sign delay gradients and missed amplitude-collapse optima.
   - A useful sub-angle: are there regimes where any law that vanishes at R = 0 (non-invasive, "demand-controlled") must be nonlinear? This would make the PHT-vs-linear trade-off precise.

---

## 4. Most threatening papers (top 5)
1. Krylov, Dylov, Rosenblum, *Chaos* 30, 033126 (2020): a neural-network policy on mean-field history for desync (RL). Threatens (a).
2. Goldobin & Pikovsky, *Prog. Theor. Phys. Suppl.* 161, 43 (2006): nonlinear delayed feedback does not shift the transition. Threatens (c).
3. Ozawa & Kori, *PRE* 103, 062217 (2021): OA analysis of feedback desync, with an explicit remark that nonlinear F does not change linear stability. Threatens (c).
4. Popovych, Hauptmann, Tass, *PRL* 94, 164102 (2005) and follow-ups: nonlinear delayed mean-field feedback with R ~ K^(-1/2). Threatens (c) and is a baseline for (a).
5. Böttcher, Antulov-Fantulin, Asikis, *Nat. Commun.* 13, 333 (2022), with Asikis et al., *PRR* 4, 013221 (2022): differentiable-simulator neural control of Kuramoto. Threatens (a).
- Honourable mentions:
  - Fujii et al. arXiv:2607.10759 (2026);
  - Oprea et al. arXiv:2304.01329 (learned delays);
  - V. & K. Pyragas, Phys. Lett. A 2011 (gradient-adapted delay);
  - Gout et al. *Nonlinear Dyn.* 2018 (symbolic sync control).

---

## 5. Items flagged UNVERIFIED / to check manually
- Full text of PHT PRL 2005, Biol. Cybern. 2006 and J. Biol. Phys. 2008: is R ~ K^(-1/2) derived analytically or only numerically? Does any of them state that the incoherent state stays linearly unstable?
- Full text of Goldobin & Pikovsky 2006: the exact feedback forms and whether the PHT law Z^2 Z\*(t - tau) is treated.
- Venue details:
  - Montaseri et al. 2013 (*Chaos* 23, 033122?);
  - Franci et al. 2012 MCSS DOI;
  - Pyragienė & Pyragas 2023 journal version;
  - Ratas & Pyragas 2014/2018 DOIs;
  - authorship of Phys. Lett. A 2011 DOI 10.1016/j.physleta.2011.08.072;
  - the Tukhlina et al. 2007 article number (011918 vs 011019).
- Daido 1990 (J. Stat. Phys.): cited by Omel'chenko & Gottwald, but not checked directly.
- Network note: the following hosts were blocked in this session and would be needed to check full texts: journals.aps.org, link.springer.com, pmc.ncbi.nlm.nih.gov / www.ncbi.nlm.nih.gov, scholarpedia.org, core.ac.uk, osti.gov, api.crossref.org, stat.physik.uni-potsdam.de, biorxiv.org, proceedings.mlr.press.

---

## References (links/DOIs)

**Delayed and nonlinear feedback desynchronization**
- Pyragas K. (1992) Phys. Lett. A 170, 421. https://doi.org/10.1016/0375-9601(92)90745-8
- Rosenblum M., Pikovsky A. (2004) PRL 92, 114102. https://doi.org/10.1103/PhysRevLett.92.114102 (PubMed 15089140)
- Rosenblum M., Pikovsky A. (2004) PRE 70, 041904. https://doi.org/10.1103/PhysRevE.70.041904
- Popovych O.V., Hauptmann C., Tass P.A. (2005) PRL 94, 164102. https://doi.org/10.1103/PhysRevLett.94.164102
- Popovych O.V., Hauptmann C., Tass P.A. (2006) Biol. Cybern. 95, 69. https://doi.org/10.1007/s00422-006-0066-8
- Popovych O.V., Hauptmann C., Tass P.A. (2006) IJBC 16, 1977. https://doi.org/10.1142/S0218127406015830
- Popovych O.V., Hauptmann C., Tass P.A. (2008) J. Biol. Phys. 34, 267. https://doi.org/10.1007/s10867-008-9068-1
- Popovych O.V. et al. (2017) PLoS ONE 12, e0173363. https://doi.org/10.1371/journal.pone.0173363
- Popovych O.V., Lysyansky B., Tass P.A. (2017) Sci. Rep. 7. https://doi.org/10.1038/s41598-017-01067-x
- Popovych O.V., Tass P.A. (2018) Front. Physiol. 9, 46. https://doi.org/10.3389/fphys.2018.00046
- Dovzhenok A. et al. (2013) PLoS ONE (failure of delayed feedback DBS). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3585780/
- Tukhlina N. et al. (2007) PRE 75, 011918. https://www.doi.org/10.1103/PHYSREVE.75.011918
- Montaseri G. et al. (2013) arXiv:1305.4405. https://arxiv.org/abs/1305.4405
- Rosenblum M. (2020) Chaos 30, 093131. https://doi.org/10.1063/5.0019823 (arXiv:2006.14355)
- Rosenblum M. (2024) Front. Netw. Physiol. 4, 1358146. https://doi.org/10.3389/fnetp.2024.1358146
- Mau E.T.K., Rosenblum M. (2023) Chaos 33, 073112. https://doi.org/10.1063/5.0142067
- Tass P.A. (2003) Biol. Cybern. 89, 81. https://doi.org/10.1007/s00422-003-0425-7
- Franci A. et al. (2012) Desynchronization and inhibition of Kuramoto oscillators by scalar mean-field feedback. https://hal-centralesupelec.archives-ouvertes.fr/hal-00782002

**Optimal and phase-based control**
- Wilson D., Moehlis J. (2014) SIADS 13, 276 (Optimal chaotic desynchronization). https://sites.engineering.ucsb.edu/~moehlis/moehlis_papers/chaotic_desync.pdf
- Wilson D., Moehlis J. (2022) Annu. Rev. Control 54, 327. https://doi.org/10.1016/j.arcontrol.2022.05.002
- Moehlis J., Zimet, Rajabi (2025) arXiv:2509.19531. https://arxiv.org/abs/2509.19531
- Rajabi F., Gibou F., Moehlis J. (2026) arXiv:2609.16449. https://arxiv.org/abs/2609.16449

**OA and mean-field analyses**
- Goldobin D.S., Pikovsky A. (2006) Prog. Theor. Phys. Suppl. 161, 43. http://www.stat.physik.uni-potsdam.de/~pikovsky/pdffiles/2006/ptp_suppl.pdf ; https://www.osti.gov/etdeweb/biblio/20776006
- Ozawa A., Kori H. (2021) PRE 103, 062217. https://doi.org/10.1103/PhysRevE.103.062217 (arXiv:2102.04116)
- Métivier D., Gupta S. (2020) J. Stat. Phys. https://doi.org/10.1007/s10955-019-02299-z (arXiv:1808.10436)
- Fujii N. et al. (2026) arXiv:2607.10759. https://arxiv.org/abs/2607.10759
- Pyragienė T., Pyragas K. (2023) arXiv:2310.12157. https://arxiv.org/abs/2310.12157
- Pyragas K., Fedaravičius A.P., Pyragienė T. (2021) PRE 104, 014203. https://doi.org/10.1103/PhysRevE.104.014203
- Novičenko V. (2015) PRE 92, 022919. https://doi.org/10.1103/PhysRevE.92.022919
- Kobayashi Y., Kori H. (2009) New J. Phys. (arXiv:0902.3524). https://arxiv.org/abs/0902.3524
- Takemoto K. (2026) Chaos 36, 073138 (arXiv:2605.14492). https://arxiv.org/abs/2605.14492
- Omel'chenko O.E., Gottwald G.A. (2025) arXiv:2511.03700. https://arxiv.org/abs/2511.03700

**RL and learning-based DBS**
- Krylov D., Dylov D.V., Rosenblum M. (2020) Chaos 30, 033126. https://doi.org/10.1063/1.5128909 (arXiv:1909.12154)
- Krylov D. et al. (2020) IJCAI. https://www.ijcai.org/Proceedings/2020/394 (arXiv:2002.10948); code https://github.com/cviaai/RL-DBS
- Agarwal H., Rathore H. (2023) NER, arXiv:2212.13260. https://arxiv.org/abs/2212.13260
- Cho C.-H. et al. (2024) IEEE TNSRE 32, 3615. https://doi.org/10.1109/TNSRE.2024.3465243
- Mitchell B.A., Petzold L.R. (2018) Sci. Rep. 8, 10721. https://doi.org/10.1038/s41598-018-29134-x

**Differentiable and neural control, delays, symbolic regression**
- Böttcher L., Antulov-Fantulin N., Asikis T. (2022) Nat. Commun. 13, 333. https://doi.org/10.1038/s41467-021-27590-0
- Asikis T., Böttcher L., Antulov-Fantulin N. (2022) PRR 4, 013221. https://doi.org/10.1103/PhysRevResearch.4.013221
- Novičenko V. (2020) Comment, arXiv:2003.01596. https://arxiv.org/abs/2003.01596 ; original Phys. Lett. A (2011). https://doi.org/10.1016/j.physleta.2011.08.072
- Zhu Q., Guo Y., Lin W. (2021) ICLR, arXiv:2102.10801. https://arxiv.org/abs/2102.10801
- Oprea M. et al. (2023) arXiv:2304.01329. https://arxiv.org/abs/2304.01329
- Monsel T. et al. (2023/24) arXiv:2306.14545. https://arxiv.org/abs/2306.14545 ; torchdde https://pypi.org/project/torchdde , https://thibmonsel.github.io/torchdde
- SciMLSensitivity DDE example. https://docs.sciml.ai/SciMLSensitivity/dev/examples/dde/delay_diffeq/ ; DelayDiffEq paper arXiv:2208.12879
- Gout J. et al. (2018) Nonlinear Dyn. 91, 1001. https://doi.org/10.1007/s11071-017-3925-z (arXiv:1612.05276)
- Explainable MLC, arXiv:2001.10056. https://arxiv.org/abs/2001.10056
- Symbolic representations of NN controllers, arXiv:2307.15456. https://arxiv.org/abs/2307.15456
- SymTorch, arXiv:2602.21307. https://arxiv.org/abs/2602.21307
