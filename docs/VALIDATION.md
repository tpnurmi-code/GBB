# Glass-Box Brain (GBB) Validation

**Status:** active validation programme  
**Last updated:** 19 December 2026

**D14 update.** All five initializations passed joint recovery of $\tau$, intrinsic drive and nonlinear directed interactions from noise-free latent trajectories under the extended protocol. The earlier 10,000-step protocol passed two of five. [Section 12](#12-d14-latent-positive-results) reports the full results. The noiseless-CBV pilot is in progress.

This document records the scientific and technical validation state of the Glass-Box Brain (GBB) project. It is intentionally more conservative than a model description: predictive accuracy alone is not treated as evidence that an exported quantity is mechanistically identifiable.

The validation programme therefore asks, in sequence:

1. Can the model predict held-out data?
2. Can a named parameter be recovered when ground truth is known?
3. Is the recovered parameter stable across optimization seeds?
4. Does prediction actually depend on the recovered parameter?
5. Does the parameter disappear or reverse when the generating mechanism disappears or reverses?
6. Can multiple named mechanisms be recovered simultaneously without substituting for one another?
7. Does recovery survive the CBV observation transform and measurement nuisance?
8. Does useful recovery persist when the data-generating system no longer exactly matches GBB?
9. Are stable parameter maps obtainable from real 7T-CBV data?
10. Do those empirical quantities agree with independent biological evidence?

A GBB output is therefore treated as a **candidate mechanistic / effective dynamical quantity** only to the degree supported by the relevant validation stage.

---

## 1. Interpretation boundaries

The following terminology is used throughout this document.

### Effective timescale $\tau_i$

The GBB timescale parameter represents a model-level persistence / relaxation timescale of a neural-population state.

It must not currently be interpreted as a literal membrane time constant or another uniquely defined microscopic physiological constant.

### Intrinsic drive $d_i$

Intrinsic drive represents signed endogenous forcing / set-point bias acting on the modeled neural state.

It does not by itself identify excitatory/inhibitory balance, neurotransmitter identity, or a specific cellular source.

### Directed linear interaction $W_{ij}$

$W_{ij}$ represents a directed model interaction from source node $j$ to target node $i$.

It is not automatically anatomical connectivity or proof of biological causality.

### Directed nonlinear interaction $f_{ij}(z)$

$f_{ij}(z)$ represents the realized nonlinear contribution of source node $j$ to target node $i$ as a function of source state $z$.

Again, it is a model-level directed effective interaction, not direct anatomical connectivity.

---

# 2. Validation ladder

The validation programme currently follows this progression:

```text
software / pipeline verification
        ↓
timescale isolation and falsification
        ↓
intrinsic-drive isolation and gauge analysis
        ↓
matched quantitative drive recovery
        ↓
drive robustness to CBV observation nuisance
        ↓
directed linear interaction recovery
        ↓
directed nonlinear interaction-function recovery
        ↓
joint τ + d + nonlinear interaction recovery
        ↓
mechanism-substitution controls
        ↓
structural generator mismatch
        ↓
real 7T-CBV feasibility / reproducibility
        ↓
independent biological validation
```

The project has completed the isolated $\tau$, intrinsic-drive, D12 linear-interaction, and D13 nonlinear-interaction stages under controlled synthetic assumptions. D14 has completed the latent positive benchmark. Joint recovery from CBV and the mechanism-substitution controls remain open.

---

# 3. Architectural choices established by validation

Several present GBB architectural restrictions were not chosen only for convenience. They arose directly from failed or ambiguous identifiability experiments.

## 3.1 Do not inject unrestricted extractor context into every CfC step

An early timescale ablation compared two otherwise similar configurations:

- repeated H1/extractor context injected into the CfC dynamics at every recurrent step;
- extractor context used for initialization ($h_0$) but not repeatedly injected into the recurrent drive.

The repeated-context configuration could predict extremely well while recovering an essentially inverted timescale hierarchy. The initialization-only configuration preserved both predictive performance and timescale recovery.

This showed that a powerful recurrent context shortcut can let the network explain trajectories without using the intended persistence mechanism.

**Mechanistic policy:** for the validated mechanistic configuration, context may initialize the recurrent state, but it is not supplied as an unrestricted bypass at every CfC update.

---

## 3.2 Fix the CfC gate to $g=1$ for the mechanistic model

With a learned gate, the model had two ways to express persistence:

$$
\tau_i
$$

and a state-dependent learned gate.

Timescale itself could be reproducible while the gate-derived effective persistence was not. In one learned-gate run, effective-persistence recovery was approximately $r\approx0.058$ despite excellent $\tau$ recovery.

The fixed-gate configuration uses

$$
g=1,
$$

so persistence is carried through the explicit exponential relaxation term rather than redistributed between a learned gate and $\tau$.

Across five independent fixed-gate runs, mean recovery was approximately:

- resting $\tau$: $r\approx0.989$;
- dynamic $\tau$: $r\approx0.988$;
- effective persistence: $r\approx0.986$.

The fixed-gate model gave up some predictive flexibility but substantially improved mechanistic uniqueness and calibration.

**Mechanistic policy:** $g=1$ is the default interpretation-oriented CfC configuration.

---

## 3.3 Protect intrinsic drive from alternative bias pathways

Early drive experiments demonstrated that an exported “drive” quantity could be strongly correlated with a latent hierarchy while other unrestricted paths carried the actual predictive role.

The later protected-drive design removes or constrains competing node-specific bias routes and places the explicit drive inside the nonlinear state update.

**Mechanistic policy:** an exported drive map is only interpreted when the architecture prevents obvious nuisance paths from representing the same constant forcing.

---

## 3.4 Anchor nonlinear edge functions at zero

The nonlinear validation graph uses

$$
f_{ij}(z)
=
\sum_k c_{ijk}
\left[
\exp\left(-\frac{(z-\mu_k)^2}{2\sigma^2}\right)
-
\exp\left(-\frac{\mu_k^2}{2\sigma^2}\right)
\right].
$$

Therefore,

$$
f_{ij}(0)=0.
$$

Without this anchor, an edge function could represent a constant offset and partially substitute for intrinsic drive.

**Mechanistic policy:** nonlinear interaction functions used in matched identifiability tests are explicitly anchored.

---

# 4. Effective-timescale validation

## 4.1 Early context-path ablation

The initial flexible implementation showed an important failure mode:

> very high predictive accuracy can coexist with incorrect mechanistic parameter recovery.

When extractor context was repeatedly supplied to the recurrent drive, the model retained excellent prediction but the recovered $\tau$ hierarchy could be almost inverted.

When the context was restricted primarily to $h_0$, timescale recovery became strong while prediction remained excellent.

Representative corrected recovery included approximately:

- prediction correlation $\approx 0.9998$;
- resting-$\tau$ Pearson $r\approx0.992$;
- MAE $\approx0.25$ s in an early corrected run.

This experiment established the present context-routing policy.

---

## 4.2 Multi-seed timescale recovery

After removing the repeated-context shortcut, timescale ordering became reproducible across optimization seeds.

However, learned-gate behavior remained unstable, motivating the fixed-gate experiment.

---

## 4.3 Tau intervention sensitivity

Recovering a parameter map is not sufficient if prediction does not depend on it.

Across five seeds, interventions on the learned $\tau$ map produced large predictive effects:

- spatially uniformizing $\tau$ increased MSE by about **3.78× on average**;
- shuffling the same learned $\tau$ values across nodes increased MSE by about **6.97× on average**.

The effect occurred in every seed.

This closes an important loophole: the recovered timescale hierarchy is not merely a passive readout of some other latent structure. The node-specific spatial arrangement materially contributes to prediction.

---

## 4.4 A03 fixed-gate benchmark

The fixed-gate architecture produced strong five-seed recovery:

$$
r_{\tau,\mathrm{rest}}\approx0.989,
$$

$$
r_{\tau,\mathrm{dynamic}}\approx0.988,
$$

$$
r_{\mathrm{effective\ persistence}}\approx0.986.
$$

A representative fixed-gate pilot gave:

- $r\approx0.990$;
- MAE $\approx0.13$ s;
- slope $\approx0.94$;
- CCC $\approx0.98$.

At the final checkpoint of that pilot, slope was approximately $1.014$.

This made the fixed-gate architecture preferable for mechanistic GBB even when a more flexible gate could sometimes achieve slightly better pure prediction.

---

## 4.5 Tau null and reversed falsification controls

Two falsification controls were then used.

### Reversed hierarchy

The original regional timescale hierarchy was reversed while preserving the same set of values.

All five seeds recovered the reversed ordering.

Across the reversed runs, approximately:

$$
r=0.991,
\qquad
\rho=0.959,
\qquad
CCC=0.961,
$$

and correlation with the **original** hierarchy was approximately

$$
r=-0.990.
$$

This strongly indicates that the learned hierarchy follows the generated dynamics rather than a fixed anatomical prior.

### Flat/null hierarchy

For the null control, the true spatial $\tau$ map was constant.

The originally pre-specified automatic criterion was not formally satisfied in every seed: 3/5 seeds met all automatic conditions because two seeds showed global mean biases of approximately $-0.520$ s and $-0.622$ s.

However, the spatial objective of the null control was strongly satisfied:

- learned spatial SD fell to approximately **3.5%** of the positive-control spatial SD on average;
- learned regional range fell to approximately **1.75%** of the positive-control regional range on average.

Thus the model did not invent a substantial regional hierarchy when no spatial hierarchy existed.

### Tau conclusion

The transparent interpretation is:

> Spatial timescale identity is strongly recoverable and falsifiable under the controlled synthetic benchmark, while absolute global timescale calibration retains some uncertainty in the flat-map null condition.

This is stronger and more accurate than either calling the null an unconditional PASS or calling the entire tau stage a failure.

---

# 5. Intrinsic-drive validation

The drive validation programme was intentionally longer because early experiments exposed several distinct gauges.

---

## 5.1 D1 — fixing tau does not solve the drive inversion

One hypothesis was that $\tau$ was absorbing the drive hierarchy.

In D1, $\tau$ was fixed to the exact ground-truth value.

The recovered drive remained strongly inverted.

Therefore the original drive problem was **not primarily caused by tau stealing the drive signal**.

---

## 5.2 D2 — explicit drive becomes functionally important but remains sign-reversed

D2 removed the unrestricted node bias and used an explicit node-specific drive parameter.

The recovered spatial pattern was still globally reversed, but the explicit drive now became genuinely necessary for prediction.

Interventions showed:

- zeroing drive increased error substantially;
- shuffling drive increased error strongly;
- sign-flipping drive increased error strongly.

This was qualitatively different from the earlier architecture, where an exported drive pathway could be globally important while its node-specific spatial arrangement mattered much less.

D2 therefore indicated:

$$
\boxed{
\text{a genuine node-specific drive mechanism had been isolated, but its latent orientation remained ambiguous}
}
$$

This motivated an explicit orientation anchor rather than further blaming tau.

---

## 5.3 D8 — protected sign/orientation architecture

The protected architecture constrained the sign relationship between drive and the modeled output pathway.

This removed the global sign ambiguity.

Across five seeds, signed spatial recovery became highly stable:

- Pearson $r$ approximately $0.993$–$0.996$;
- sign accuracy $=1.0$ in every seed.

However, prediction and absolute scale remained optimization dependent.

---

## 5.4 D8c-long — prediction convergence improves, scale gauge remains

Longer loss-based training was used to test whether D8's scale distortion was merely premature stopping.

The longer runs largely solved the prediction-convergence issue.

Representative five-seed best-loss results were approximately:

| Seed | held-out MSE | drive $r$ | slope | CCC | sign |
|---|---:|---:|---:|---:|---:|
| 1 | ~0.00210 | ~0.994 | ~2.06 | ~0.78 | 1.0 |
| 2 | ~0.00212 | ~0.993 | ~2.10 | ~0.77 | 1.0 |
| 3 | ~0.00222 | ~0.993 | ~2.06 | ~0.78 | 1.0 |
| 4 | ~0.00169 | very high | ~2.1-level | ~0.77-level | 1.0 |
| 5 | ~0.002-level | very high | ~2.1-level | ~0.77-level | 1.0 |

The exact key conclusion is more important than tiny per-seed differences:

- sign and ordering are highly reproducible;
- prediction can converge very well;
- absolute drive scale remains distorted by approximately a factor of two.

Therefore D8 solved **orientation identifiability**, but not **absolute-scale identifiability** in the flexible architecture.

This was the reason to proceed to an exact generator-matched positive control instead of adding further ad-hoc decoder constraints.

---

# 6. D9 — generator-matched quantitative intrinsic-drive recovery

D9 asked whether intrinsic drive itself is quantitatively identifiable when the dynamical and observation equations are correctly specified.

For D9a/D9b, the only trainable parameters were the 18 node-specific $d_i$ values.

There was no:

- feature extractor;
- FastKAN;
- nuisance latent state;
- flexible decoder;
- learned HRF;
- node bias;
- post-hoc calibration.

This makes D9 an oracle positive-control benchmark rather than a realistic end-to-end model.

---

## 6.1 D9-0 — generator parity

The direct implementation reproduced the saved generator trajectories at approximately machine precision:

$$
\text{max absolute error}\sim3\times10^{-8}.
$$

Parity therefore passed before parameter recovery was interpreted.

---

## 6.2 D9a — latent-state drive recovery

When fitting the exact latent neural trajectory, drive recovery was essentially exact.

Representative seed-1 values included:

$$
\text{slope}\approx0.999999999,
$$

$$
CCC=1.0,
$$

$$
\text{sign accuracy}=1.0,
$$

with drive RMSE on the order of

$$
10^{-10}.
$$

The multi-seed matched benchmark converged to the same solution.

### D9a conclusion

$$
\boxed{
\text{When the latent dynamics are correctly specified, intrinsic drive is quantitatively identifiable.}
}
$$

---

## 6.3 D9b — noiseless CBV recovery

The fitted $d_i$ values generated neural trajectories which were then passed through the fixed true synthetic CBV observation model.

Drive remained essentially exactly recoverable.

Therefore the deterministic CBV transform itself does not destroy drive magnitude identifiability under matched assumptions.

### D9 interpretation

The approximately two-fold scale distortion seen in D8 is therefore best explained by gauge freedom in the more flexible architecture, rather than by a fundamental inability of the underlying trajectories or CBV transform to identify $d_i$.

---

# 7. D10 — observation-noise robustness of intrinsic drive

**Status: CLOSED for matched-generator, temporally varying observation nuisance**

D10 preserved the validated underlying neural trajectories and added observation nuisance after generation. This isolates measurement-noise robustness from changes in the latent dynamics.

Noise-to-reference ratio (NRR) was defined using nuisance RMS relative to the demeaned CBV signal RMS.

---

## 7.1 D10F full-mixture noise-strength curve

The full-mixture benchmark remained remarkably accurate over the complete tested range.

Approximate aggregate recovery:

| NRR | Pearson $r$ | slope | CCC | sign accuracy |
|---:|---:|---:|---:|---:|
| 0 | 1.000000 | 1.000000 | 1.000000 | 1.00 |
| 0.0625 | 1.000000 | 0.999727 | 1.000000 | 1.00 |
| 0.125 | 0.999999 | 0.999453 | 0.999999 | 1.00 |
| 0.25 | 0.999995 | 0.998907 | 0.999995 | 1.00 |
| 0.50 | 0.999981 | 0.997815 | 0.999978 | 1.00 |
| 1.00 | 0.999924 | 0.995634 | 0.999913 | 1.00 |

At NRR $=1.0$, nuisance RMS equals the demeaned CBV-signal RMS, yet parameter recovery remains extremely strong.

---

## 7.2 Noise-component attribution

At NRR $=0.25$, individual nuisance classes were tested separately.

Approximate results:

| Noise class | Pearson $r$ | slope | CCC | sign | drive RMSE |
|---|---:|---:|---:|---:|---:|
| white | 0.999998 | 0.999382 | 0.999997 | 1.00 | 0.000680 |
| AR(1) | 0.999992 | 0.999655 | 0.999992 | 1.00 | 0.001222 |
| low-frequency/global+drift | 0.999997 | 0.999514 | 0.999997 | 1.00 | 0.000709 |
| physiological-like | ~1.000000 | 0.999787 | ~1.000000 | 1.00 | 0.000292 |
| motion-like | ~1.000000 | 0.998958 | 0.999998 | 1.00 | 0.000644 |
| full mixture | 0.999995 | 0.998907 | 0.999995 | 1.00 | 0.000982 |

No tested temporally varying nuisance class caused substantial drive-identifiability failure in the matched system.

---

## 7.3 Independent noise realizations

Optimizer-seed replication alone is not equivalent to Monte-Carlo noise replication.

D10 therefore also used five genuinely independent noise realizations at NRR $=0.25$ and NRR $=1.0$.

At NRR $=0.25$:

- mean Pearson $r=0.9999958$;
- slope $=0.999935\pm0.000909$;
- CCC $=0.9999947$;
- sign accuracy $=1.0$;
- drive RMSE $\approx9.69\times10^{-4}$.

At NRR $=1.0$:

- mean Pearson $r=0.999932$;
- slope $=0.999752\pm0.003641$;
- CCC $=0.999915$;
- sign accuracy $=1.0$.

Across individual high-noise realizations, slopes remained approximately $0.996$–$1.004$, with correct signs in every case.

### D10 conclusion

Under the correctly specified matched system:

$$
\boxed{
\text{intrinsic drive remains highly identifiable through severe temporally varying CBV observation nuisance}
}
$$

This does **not** establish robustness to:

- unknown node-specific constant offsets;
- haemodynamic-model misspecification;
- neural-process noise;
- subject-to-subject mechanistic heterogeneity;
- preprocessing mismatch;
- structural model misspecification.

---

# 8. D12 — sparse directed linear interaction recovery

**Status: CLOSED / PASS**

D12 tested whether the GBB/CfC architecture can recover a sparse signed directed linear interaction graph.

## 8.1 Benchmark

The benchmark used:

- 18 nodes;
- exactly 8 directed edges;
- 4 positive and 4 negative edges;
- no self-edges;
- no reciprocal edge pairs;
- 4 synthetic subjects;
- 18 source-specific runs per subject;
- 72 runs total;
- neural $dt=0.1$ s;
- 120 s per run;
- fMRI TR $=2.5$ s;
- zero drive;
- zero neural noise;
- zero observation noise;
- zero intersubject heterogeneity;
- $h_0=0$.

Graph orientation is

$$
W[\mathrm{target},\mathrm{source}],
$$

with recurrent interaction

$$
\mathbf zW^\top.
$$

The final D12c benchmark used the exact exponential CfC update rather than relying on an Euler approximation.

---

## 8.2 Oracle parity

Maximum discrepancies between matched benchmark generation and the actual GBB/CfC implementation were approximately:

$$
2.997\times10^{-8}
$$

for latent trajectories and

$$
2.972\times10^{-8}
$$

after noiseless CBV observation.

---

## 8.3 Positive recovery

Five latent-state seeds and five noiseless-CBV seeds recovered the known graph essentially exactly, including:

- topology;
- direction;
- sign;
- absolute interaction strength.

---

## 8.4 Zero-network control

For true

$$
W=0,
$$

five latent and five noiseless-CBV seeds recovered effectively zero interaction structure.

Formal null criteria included:

$$
\max|\hat W|<10^{-3},
$$

$$
RMSE<10^{-4},
$$

and zero recovered edges exceeding $10^{-3}$.

### D12 conclusion

> Under matched controlled synthetic conditions, GBB quantitatively recovers sparse signed directed linear model interactions, including topology, direction, sign and absolute strength, while recovering approximately zero interaction structure when the true network is absent. This survives the deterministic CBV observation transform and implementation inside the actual GBB/CfC architecture.

D12 does not establish anatomical or real-world causal connectivity.

---

# 9. D13 — sparse directed nonlinear interaction-function recovery

**Status: CLOSED / PASS**

D13 generalized D12 from scalar linear weights to complete nonlinear edge-local interaction functions.

---

## 9.1 Explicit anchored Gaussian-RBF graph

The validated interaction representation is

$$
f_{ij}(z)
=
\sum_k c_{ijk}
\left[
\exp\left(-\frac{(z-\mu_k)^2}{2\sigma^2}\right)
-
\exp\left(-\frac{\mu_k^2}{2\sigma^2}\right)
\right].
$$

The graph is explicit in

$$
[\mathrm{target},\mathrm{source},\mathrm{basis}]
$$

orientation.

### Important scope statement

This is **not yet the unrestricted production FastKAN graph**.

The explicit RBF parameterization was intentionally used first because it provides a well-defined per-edge nonlinear function with fewer normalization and gauge ambiguities.

D13 therefore validates the nonlinear interaction concept under this constrained, interpretable formulation.

---

## 9.2 Why function-space evaluation is primary

Raw RBF coefficients can be non-unique because correlated basis functions may produce almost identical realized functions.

The primary evaluation is therefore in function space:

- edge topology;
- edge-function correlation;
- function RMSE;
- Lin's CCC;
- local gain at $z=0$;
- nonedge function energy.

Coefficient RMSE is retained as a secondary diagnostic only.

---

## 9.3 Positive latent recovery

Across five seeds:

$$
AUROC=AUPRC=P@K=R@K=1.
$$

Approximately:

$$
r_f=0.9999994,
$$

$$
CCC_f=0.9999993,
$$

$$
RMSE_f=5.23\times10^{-5},
$$

$$
r_{\mathrm{gain}}\approx0.999999,
$$

with nonedge RMS approximately

$$
3.12\times10^{-5}.
$$

---

## 9.4 Positive noiseless-CBV recovery

Across five seeds, topology metrics again equalled 1.

Approximately:

$$
r_f=0.9999985,
$$

$$
CCC_f=0.9999982,
$$

$$
RMSE_f=8.30\times10^{-5},
$$

with nonedge RMS approximately

$$
3.09\times10^{-5}.
$$

---

## 9.5 Zero-function controls

### Latent null

Across five seeds:

- function RMSE $\approx3.03\times10^{-5}$;
- worst maximum edge RMS $\approx9.83\times10^{-5}$;
- zero functions exceeded $10^{-3}$.

### Noiseless-CBV null

Across five seeds:

- function RMSE $\approx3.05\times10^{-5}$;
- worst maximum edge RMS $\approx1.21\times10^{-4}$;
- zero functions exceeded $10^{-3}$.

### D13 conclusion

> Under matched controlled synthetic conditions, the GBB architecture recovers sparse directed nonlinear interaction functions $f_{ij}(z)$, including topology, direction, functional shape and local gain, from both latent dynamics and noiseless CBV observations, while recovering effectively zero functions when the true network is absent.

D13 validates the **explicit anchored Gaussian-RBF interaction module**, not yet the unrestricted production FastKAN graph.

---

# 10. D14 — joint recovery of $\tau_i$, $d_i$, and $f_{ij}$

**Status: ACTIVE**

D14 tests whether the principal mechanistic quantities remain distinguishable when estimated **simultaneously** from the same observations.

The matched update is

$$
z_i(t+\Delta t)
=
e^{-\Delta t/\tau_i}z_i(t)
+
\left(1-e^{-\Delta t/\tau_i}\right)
\tanh
\left[
s_i(t)
+
d_i
+
\sum_{j\ne i}f_{ij}(z_j(t))
\right].
$$

Only three mechanistic families are trainable:

$$
\tau_i,\qquad d_i,\qquad f_{ij}.
$$

No tau, drive, or graph ground truth is used in the optimization objective.

---

## 10.1 D14 architecture

The joint benchmark uses:

- explicit per-node $\tau_i$;
- explicit protected per-node drive;
- fixed $g=1$;
- explicit anchored RBF graph;
- no node bias;
- $h_0=0$;
- no repeated extractor context;
- no residual shortcut;
- no fMRI input injected into each recurrent step.

Only:

```text
cfc.node_tau_raw
cfc.node_drive_raw
explicit_rbf_graph.raw_coeff
```

are trainable.

Tau is bounded approximately to 1.5–4.5 s.

Initial conditions for fitting are:

$$
\tau_i=3.0\ {\rm s},
$$

$$
d_i=0,
$$

with small random graph coefficients.

---

## 10.2 D14 benchmark

The current matched benchmark contains:

- 18 nodes;
- heterogeneous known node-specific $\tau_i$;
- heterogeneous signed known $d_i$;
- the sparse nonlinear D13 graph;
- 4 synthetic subjects;
- 18 source-specific runs per subject;
- 72 runs total;
- 54 training runs;
- 18 held-out runs from synthetic subject 001;
- neural $dt=0.1$ s;
- 120 s/run;
- TR $=2.5$ s;
- 48 CBV samples/run.

The current headline positive benchmark is noise-free and matched by design.

Its purpose is first to answer:

> if the intended equations are correct, are the three mechanism families jointly recoverable?

It is not intended as a realistic simulation of human cortex.

---

## 10.3 D14 oracle parity

Before optimization, the true parameters are inserted into the actual GBB model.

Maximum discrepancies:

$$
3.087\times10^{-8}
$$

for latent dynamics and

$$
3.040\times10^{-8}
$$

for noiseless CBV.

**Oracle parity: PASS.**

Thus a later matched-recovery failure cannot reasonably be attributed to benchmark/model equation mismatch.

---

## 10.4 D14 acceptance criteria

### Tau

Required:

$$
r\ge0.95,
$$

$$
CCC\ge0.95,
$$

slope $0.85$–$1.15$,

$$
MAE<0.25\ {\rm s}.
$$

### Drive

Required:

$$
r\ge0.95,
$$

$$
CCC\ge0.95,
$$

slope $0.85$–$1.15$,

$$
MAE<0.04,
$$

and sign accuracy $=1$.

### Nonlinear graph

Required:

$$
AUROC\ge0.99,
$$

$$
AUPRC\ge0.95,
$$

$$
P@K=R@K=1,
$$

$$
r_f\ge0.99,
$$

$$
CCC_f\ge0.98,
$$

$$
RMSE_f<0.002,
$$

$$
r_{\mathrm{gain}}\ge0.98,
$$

local-gain slope $0.85$–$1.15$,

orientation-sign accuracy $=1$,

and

$$
RMS_{\mathrm{nonedge}}<0.001.
$$

Global PASS requires tau, drive, and graph all to pass simultaneously.

---

# 11. D14 fixed-10k latent positive experiment

The original fixed-budget experiment used:

- 10,000 Adam steps;
- base LR 0.005 for tau;
- base LR 0.005 for drive;
- base LR 0.01 for the RBF graph;
- late piecewise schedule:
  - steps 1–3800: full LR;
  - steps 3801–5200: $0.2\times$;
  - step 5201 onward: $0.04\times$;
- up to 300 L-BFGS iterations;
- identical protocol across seeds.

The acceptance thresholds are not modified between seeds.

---

## 11.1 Seed 1

**GLOBAL PASS**

Tau:

$$
r=0.999994,
$$

$$
MAE=0.00114\ {\rm s},
$$

$$
slope=0.99810,
$$

$$
CCC=0.999992.
$$

Drive:

$$
r=0.999997,
$$

$$
MAE=0.000304,
$$

$$
slope=0.99837,
$$

$$
CCC=0.999996,
$$

sign accuracy $=1$.

Graph:

$$
AUROC=AUPRC=P@K=R@K=1,
$$

$$
r_f=0.999605,
$$

$$
CCC_f=0.999557,
$$

$$
RMSE_f=0.001964,
$$

$$
RMS_{\mathrm{nonedge}}=0.000479.
$$

---

## 11.2 Seed 2

Tau and drive passed essentially exactly.

Graph topology, direction, sign, correlation, CCC, gain, and nonedge suppression all passed.

The only failure was:

$$
RMSE_f=0.00201809
$$

against the pre-specified criterion

$$
RMSE_f<0.002.
$$

This is approximately 0.9% above the threshold.

**Formal status: GLOBAL FAIL.**

It must remain recorded as a failure under the frozen rule.

---

## 11.3 Seed 3

**GLOBAL PASS**

Tau:

$$
r=0.999987,
$$

$$
MAE=0.00206\ {\rm s},
$$

$$
CCC=0.999979.
$$

Drive:

$$
r=0.999997,
$$

$$
MAE=0.000305,
$$

sign accuracy $=1$.

Graph:

$$
AUROC=AUPRC=P@K=R@K=1,
$$

$$
r_f=0.999590,
$$

$$
RMSE_f=0.001968,
$$

$$
RMS_{\mathrm{nonedge}}=0.000955.
$$

---

## 11.4 Seed 4

Tau and drive again passed essentially exactly.

All graph criteria passed except true-edge function RMSE:

$$
RMSE_f=0.00200594.
$$

This is approximately 0.30% above the $0.002$ threshold.

Nonedge RMS passed:

$$
RMS_{\mathrm{nonedge}}=0.000704.
$$

**Formal status: GLOBAL FAIL.**

---

## 11.5 Seed 5

The true-edge function RMSE passed (approximately 0.000954). The RMS magnitude of interactions on absent edges was approximately 0.001111, above the 0.001 limit. **GLOBAL FAIL.**

## 11.6 Fixed-budget summary

| Seed | Tau | Drive | Graph | Global | edge-function RMSE | nonedge RMS |
|---|---|---|---|---|---:|---:|
| 1 | PASS | PASS | PASS | **PASS** | 0.001964 | 0.000479 |
| 2 | PASS | PASS | FAIL | FAIL | 0.002018 | 0.000484 |
| 3 | PASS | PASS | PASS | **PASS** | 0.001968 | 0.000955 |
| 4 | PASS | PASS | FAIL | FAIL | 0.002006 | 0.000704 |
| 5 | PASS | PASS | FAIL | FAIL | 0.000954 | 0.001111 |

**Global result: 2/5.** Seeds 2 and 4 exceeded the true-edge function RMSE limit. Seed 5 exceeded the nonedge RMS limit. These classifications remain unchanged.

---

# 12. D14 latent positive results

**Global result: 5/5 PASS.** All five initializations met every criterion in Section 10.4 in the same fit. The extended experiment repeated all five seeds on the same matched benchmark and subject split. Only the optimization protocol changed.

## 12.1 Protocol and model selection

- **Data.** The loss compared predicted and generated neural trajectories directly. Each run contained 1,200 samples per node. The model was fitted to 54 runs and evaluated on 18 runs from held-out synthetic subject 001. The split seed was 1 for every initialization.
- **Parameters.** The optimizer estimated 18 timescales, 18 signed drives and five anchored RBF coefficients for each of 306 possible directed, non-self interactions. Eight directed interactions were present in the generator.
- **Adam.** Seeds 1–5 used `d14_late_piecewise` with the learning rates in Section 11. The minimum budget was 8,000 steps and the maximum was 20,000. Adaptive annealing was disabled.
- **Stopping.** Checks were recorded every 500 steps. Three consecutive checks after the minimum had to satisfy all four limits below. The controller used changes in the estimates and training loss, without consulting parameter recovery scores or held-out prediction errors.

| Change between successive checks | Required value |
|---|---:|
| Absolute relative change in normalized training loss | < 0.005 |
| RMS change in $\tau$ | < 0.0005 s |
| RMS change in $d$ | < 0.00005 |
| RMS change in realized $f_{ij}$ | < 0.00005 |

**All five runs reached 20,000 Adam steps.** No run met the early-stopping rule. Each run restored the state with the lowest normalized Adam training loss, then applied L-BFGS with a maximum of 300 iterations. L-BFGS reduced training loss in every run. The tables report the resulting fits. Scientific acceptance was assessed separately from optimizer stopping.

## 12.2 Prediction and node recovery

Training and test MSE refer to unnormalized latent trajectories. MAE measures error against the generating node parameters. CCC denotes Lin’s concordance correlation coefficient.

| Seed | Train MSE | Test MSE | τ MAE (s) | Drive MAE | τ CCC | Drive CCC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.9685e-09 | 1.7833e-09 | 0.0000671 | 0.0000591 | 0.999999995 | 0.999999904 |
| 2 | 2.1681e-09 | 1.9914e-09 | 0.0000726 | 0.0000692 | 0.999999995 | 0.999999886 |
| 3 | 2.3266e-09 | 2.1247e-09 | 0.0000727 | 0.0001598 | 0.999999995 | 0.999999489 |
| 4 | 2.2733e-09 | 2.0549e-09 | 0.0000769 | 0.0001669 | 0.999999995 | 0.999999451 |
| 5 | 3.3752e-09 | 3.0284e-09 | 0.0001038 | 0.0001987 | 0.999999990 | 0.999999235 |
| **Median** | 2.2733e-09 | 2.0549e-09 | 0.0000727 | 0.0001598 | 0.999999995 | 0.999999489 |

Across all five fits, the signs of all 18 drives were correct. Regression slopes ranged from 1.000006 to 1.000037 for $\tau$ and from 1.000118 to 1.001137 for drive.

## 12.3 Directed interaction recovery

Every fit ranked the eight true edges ahead of all 298 absent edges. AUROC, AUPRC, precision@8 and recall@8 were all 1.0, as was orientation-sign accuracy. The top-eight scores use the known number of true edges.

The benchmark evaluates realized functions on a 221-point grid. True-edge RMSE measures error in the eight generating functions. Nonedge RMS measures residual interaction magnitude on absent edges.

| Seed | Edge RMSE | Nonedge RMS | Edge CCC | Local gain r | Local gain slope |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0017705 | 0.0002812 | 0.999640 | 0.999984 | 1.003847 |
| 2 | 0.0017861 | 0.0002828 | 0.999634 | 0.999984 | 1.004788 |
| 3 | 0.0017401 | 0.0003245 | 0.999652 | 0.999985 | 1.004668 |
| 4 | 0.0017838 | 0.0002905 | 0.999634 | 0.999984 | 1.004424 |
| 5 | 0.0007252 | 0.0004351 | 0.999940 | 0.999996 | 1.001978 |
| **Median** | 0.0017705 | 0.0002905 | 0.999640 | 0.999984 | 1.004424 |

The largest edge RMSE was 0.0017861 (seed 2), 10.7% below the 0.002 limit. Seed 5 had the smallest true-edge error and the largest nonedge RMS. Its nonedge RMS fell from approximately 0.001111 in the fixed-budget experiment to 0.0004351, below the 0.001 limit.

## 12.4 Interpretation

The increase from 2/5 to 5/5 shows that the original failures were sensitive to the optimization protocol. The experiment does not isolate the contributions of additional Adam updates, state selection and L-BFGS refinement, or establish that 20,000 steps are necessary.

These five fits test sensitivity to initialization on one generated system and one split. They do not sample five different networks. Recovery of the realized functions does not establish uniqueness of the RBF coefficients or of the joint solution. Direct observation of latent activity also leaves open how much information survives haemodynamic filtering and downsampling.

---

# 13. Remaining D14 experiments required for closure

## 13.1 Latent positive multi-seed recovery — complete

The extended protocol passed 5/5 under unchanged recovery criteria. Sections 11 and 12 retain both protocols for comparison.

## 13.2 Noiseless-CBV joint recovery — pilot in progress

The seed 1 pilot fits the same three parameter families using the 48 noiseless CBV samples per node per run. It uses the known observation kernels and amplitudes. The oracle parity check in Section 10.3 verifies the forward calculation at the true parameters. Recovery from an independent initialization remains to be scored.

The pilot uses adaptive stopping with a 5,000–20,000-step Adam budget. This differs from the completed latent protocol. A comparison intended to isolate the effect of the observation transform should use the same optimizer settings in both stages.

---

## 13.3 Network-null mechanism-substitution control

Truth:

$$
f_{ij}=0,
$$

while $\tau$ remains heterogeneous and $d\neq0$.

The model should recover:

$$
\hat f\approx0
$$

without corrupting $\hat\tau$ or $\hat d$.

---

## 13.4 Drive-null mechanism-substitution control

Truth:

$$
d_i=0,
$$

while $\tau$ and nonlinear graph interactions remain heterogeneous.

The model should not invent drive to absorb recurrent network structure.

---

## 13.5 Flat-tau mechanism-substitution control

Truth:

$$
\tau_i=3\ {\rm s}
$$

for every node, while $d$ and $f$ remain heterogeneous.

The model should not manufacture spatial tau structure to absorb drive or graph effects.

---

## D14 closure criterion

A defensible closure statement would require:

1. reproducible positive joint recovery;
2. successful noiseless-CBV joint recovery;
3. successful mechanism-substitution controls.

Together, these tests would support practical joint recovery under the tested matched conditions. A claim of structural identifiability would require a separate analysis.

---

# 14. Production FastKAN scope

The project originally envisioned FastKAN as the flexible nonlinear coupling head.

The current validation evidence must be described carefully:

- D12 validates an explicit linear graph embedded in the actual GBB/CfC architecture.
- D13 validates an explicit anchored Gaussian-RBF nonlinear graph embedded in the actual GBB/CfC architecture.
- D14 currently uses the same explicit anchored RBF formulation.

Therefore the project has **not yet demonstrated full identifiability of the unrestricted production FastKAN graph**.

This distinction is deliberate rather than a defect in the validation sequence.

The explicit graph was chosen first so that topology, direction, sign, function shape, and mechanism substitution could be tested without additional normalization / mixing gauges.

A future FastKAN-specific validation should ask whether the increased flexibility preserves the same function-level recoverability.

---

# 15. Software and repository verification

Scientific validation and software verification are distinct.

Earlier repository debugging established that an apparent CI “test failure” was initially a lint / infrastructure issue rather than a model-function failure. After the final Ruff formatting issue was corrected, the then-current repository passed:

```text
All checks passed!
15 passed in 8.19s
```

Subsequent D14 integration work expanded the mechanistic test coverage further.

The purpose of this section is not to equate pytest success with scientific validity. Instead:

- Ruff / compile checks establish source-code consistency;
- pytest establishes tested implementation behavior;
- synthetic recovery establishes mechanistic identifiability under defined assumptions.

All three are required, but they answer different questions.

---

# 16. Current validation-status table

| Stage | Scientific question | Current status |
|---|---|---|
| Context-path ablation | Can extractor context bypass the intended CfC mechanism? | **Resolved: repeated recurrent context rejected** |
| Learned-gate tau | Is tau unique with a flexible gate? | **No; gate introduces persistence ambiguity** |
| Fixed-gate tau | Can heterogeneous persistence be recovered with $g=1$? | **PASS across seeds** |
| Tau intervention | Does learned tau actually affect prediction? | **PASS** |
| Tau reversed control | Does the learned hierarchy follow the data? | **PASS 5/5** |
| Tau flat/null control | Does spatial hierarchy collapse when truth is flat? | **Spatial objective strongly PASS; global-bias criterion 3/5** |
| Drive D1 | Was tau causing drive inversion? | **No** |
| Drive D2 | Does explicit node drive become functionally necessary? | **Yes; sign gauge remained** |
| Drive D8 | Is sign/orientation identifiable after anchoring? | **PASS across seeds** |
| Drive D8c-long | Is absolute scale identified in flexible GBB? | **No; ~2× scale gauge remains** |
| D9a | Is $d$ exactly recoverable from matched latent dynamics? | **PASS / essentially exact** |
| D9b | Is $d$ recoverable through noiseless CBV? | **PASS / essentially exact** |
| D10 nuisance classes | Is matched $d$ recovery robust to temporal observation nuisance? | **PASS** |
| D10 noise-strength curve | Does recovery survive severe nuisance? | **PASS through NRR 1.0** |
| D10 independent noise realizations | Is robustness reproducible across nuisance draws? | **PASS** |
| D12 linear graph positive | Can sparse signed directed linear interactions be recovered? | **CLOSED / PASS** |
| D12 linear graph null | Does the graph collapse when truth is zero? | **CLOSED / PASS** |
| D13 nonlinear graph positive | Can directed nonlinear functions be recovered? | **CLOSED / PASS** |
| D13 nonlinear graph null | Do functions collapse when truth is zero? | **CLOSED / PASS** |
| D14 oracle parity | Does GBB reproduce the joint generator at true parameters? | **PASS** |
| D14 latent joint positive | Can $\tau+d+f$ be recovered simultaneously? | **PASS — extended 5/5; original 10k 2/5** |
| D14 noiseless-CBV joint | Does joint recovery survive deterministic CBV observation? | **PILOT IN PROGRESS — seed 1** |
| D14 substitution controls | Do tau, drive and graph remain distinct when one mechanism is absent? | **PENDING** |
| Production FastKAN identifiability | Does unrestricted FastKAN preserve function recovery? | **PENDING** |
| Structural mismatch | Does useful recovery survive generator/model mismatch? | **PENDING** |
| Real 7T-CBV feasibility | Are stable empirical maps obtainable? | **PENDING** |
| External biological validation | Do GBB quantities agree with independent biology? | **PENDING** |

---

# 17. What the current evidence supports

The completed synthetic programme supports the following statements.

### Timescale

GBB can recover a heterogeneous model-level persistence hierarchy under controlled synthetic conditions once known persistence gauges are constrained.

The recovered spatial hierarchy is:

- stable across seeds;
- required for prediction;
- reversed when the true hierarchy is reversed;
- strongly collapsed when the true spatial hierarchy is removed.

Absolute global calibration is somewhat less secure in a completely flat null benchmark.

### Intrinsic drive

Intrinsic-drive sign and spatial ordering are recoverable in the protected GBB architecture.

Absolute scale remains architecture-dependent in the more flexible D8 configuration.

Under a correctly specified matched generator, drive is quantitatively recoverable from both latent dynamics and noiseless CBV and remains extremely robust to the tested temporally varying observation nuisance.

### Directed interactions

Sparse signed linear interactions and sparse nonlinear interaction functions are quantitatively recoverable under matched controlled conditions.

For the nonlinear graph, the scientifically primary object is the **realized interaction function**, not the individual RBF coefficients.

### Joint mechanisms

Under the extended protocol, all five initializations jointly recovered heterogeneous $\tau$, signed $d$ and nonlinear directed interaction functions within the predefined tolerances. This establishes repeatable recovery on the matched latent benchmark. Joint CBV recovery and mechanism-substitution controls remain open.

---

# 18. What the current evidence does not establish

The present validation does **not** justify the following claims:

- recovered $\tau$ is a literal cellular membrane time constant;
- intrinsic drive directly measures excitation/inhibition balance;
- intrinsic drive identifies transmitter systems;
- $W_{ij}$ or $f_{ij}$ is anatomical connectivity;
- a directed GBB interaction establishes biological causality;
- unrestricted production FastKAN is already identifiable;
- D14 joint recovery is already closed;
- real laminar CBV nuisance will behave like matched synthetic nuisance;
- real haemodynamics are known exactly;
- subject-to-subject mechanistic variability is already solved;
- GBB parameters are already externally biologically validated.

The appropriate real-data language is therefore:

> GBB estimates **effective, biologically interpretable dynamical quantities and mechanistic hypotheses** whose interpretation is conditional on stability, falsification, and independent validation.

---

# 19. Next validation level: structural mismatch

After D14 closure, the most informative next step is not to make the matched generator indefinitely more elaborate.

The next validation level should deliberately break the generator/model equivalence.

---

## 19.1 Independent nonlinear state-space generator

Generate trajectories from a nonlinear system that does not share the exact GBB equations.

Exact parameter equality may no longer be meaningful.

Evaluation should instead focus on system-level quantities such as:

- persistence / relaxation;
- local Jacobian structure;
- perturbation-response relationships;
- direction and sign of influence where identifiable;
- response propagation.

---

## 19.2 Biophysical neural-mass generator

A further level should use a structurally different neural-mass model, for example Wilson-Cowan-type dynamics followed by a CBV observation model.

The question becomes:

> do GBB outputs correspond to independently defined dynamical properties when the true system is not a CfC + anchored-RBF model?

This is much closer to the real neuroscience use case.

---

# 20. Real 7T-CBV feasibility stage

After synthetic identifiability has been sufficiently established, GBB should be tested on a small empirical laminar-CBV pilot.

A reasonable first pilot is:

- 1–3 subjects;
- subject-native preprocessing;
- normalized cortical depth;
- focused hand-region S1/M1;
- functionally defined mesoscale nodes;
- repeated optimization seeds;
- parameter-stability analysis.

Target maps:

- effective timescale;
- intrinsic drive;
- selected nonlinear interaction summaries.

The first empirical goal is **feasibility and reproducibility**, not proof of biological mechanism.

---

# 21. Cross-subject functional-laminar correspondence

Submillimeter cortical columns should not be assumed to have one-to-one MNI correspondence across individuals.

Group analysis should therefore follow:

```text
subject-native fitting
        ↓
depth-specific surface alignment
        ↓
anatomical constraints
        ↓
independent functional/topographic fingerprints
        ↓
hard or probabilistic cross-subject node matching
        ↓
group-level parameter summaries
```

Possible assignment methods include:

- Hungarian matching for constrained one-to-one assignment;
- regularized optimal transport for probabilistic correspondence.

Matching should rely primarily on anatomy, normalized depth, surface proximity, and **independently derived functional identity**.

GBB parameters that are later averaged or tested for reproducibility should not themselves be the primary matching features, to avoid circularity.

---

# 22. Face validity versus biological validation

If real group-level maps are produced, face validity should ask whether:

- known sensorimotor topography remains recognizable;
- depth-dependent organization is plausible;
- parameter maps are spatially coherent rather than salt-and-pepper noise;
- strongest interaction structure respects functional/anatomical relationships;
- different GBB parameters show distinct organization rather than all reproducing raw CBV amplitude;
- effects are not trivially explained by cortical depth, tSNR, or vascular signal magnitude;
- high-confidence group correspondences carry the strongest reproducible structure.

These observations would be **biological plausibility / face validity**, not independent biological validation.

Formal validation requires separate datasets, modalities, perturbations, or pre-specified external evidence.

---

# 23. Summary

The current validation programme has moved GBB beyond a purely predictive prototype.

The strongest completed results are:

1. effective-timescale recovery survives multi-seed testing, intervention, reversal, and spatial-null falsification once competing persistence paths are constrained;
2. intrinsic-drive sign and ordering are recoverable in the protected architecture, while matched-generator D9/D10 show that absolute drive itself is quantitatively identifiable and robust to severe temporally varying CBV observation nuisance;
3. D12 closes sparse signed directed linear interaction recovery under matched latent and noiseless-CBV conditions;
4. D13 closes sparse nonlinear directed interaction-function recovery, including positive and zero-function controls;
5. D14 passed joint latent recovery in 5/5 initializations under the extended protocol, compared with 2/5 at 10,000 Adam steps. The noiseless-CBV pilot is underway and mechanism-substitution tests remain pending.

The project should therefore continue to treat interpretability as something that must be **demonstrated through recovery, intervention, falsification, stability, and external validation**, rather than assumed from parameter naming or architectural transparency.
