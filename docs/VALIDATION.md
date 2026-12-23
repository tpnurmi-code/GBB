# Glass-Box Brain (GBB) — Validation

**Last updated:** 23 December 2026  
**Status:** active scientific validation; matched synthetic recovery substantially advanced, empirical observation-model validation ongoing.

GBB aims to estimate interpretable effective dynamical properties from neuroimaging: node persistence (timescale), intrinsic drive and directed interaction functions. This document distinguishes whether the software works, whether known mechanisms can be recovered in simulations, and whether actual fMRI supplies enough reproducible information to support those estimates.

## Executive summary

- **Strongest model-level result:** the D14 joint benchmark recovers timescales, drives and eight nonlinear directed interactions simultaneously in **5/5 initializations** from noise-free latent activity. The joint noise-free CBV benchmark also passed every criterion in **5/5 initializations** (median held-out MSE **3.64 × 10⁻⁹**, median τ MAE **8.92 × 10⁻⁵ s**, edge AUROC/AUPRC **1.0** for every seed). All **15 latent mechanism-substitution control fits** completed with small errors in absent/constant parameter families and preserved recovery of the remaining true mechanisms. These controls are quantitatively supportive; no formal global control gate was recorded and CBV substitution controls remain open.
- **Anatomical feasibility:** the D15–D16 pipeline produces individualized S1 cortical ribbons, depth estimates and native-EPI tissue fractions for all four additional development participants (sub-05, sub-06, sub-09, sub-10). Anatomical subdivisions are computationally reproducible but require anatomical QC.
- **Empirical limitation:** the current 7T-CBV recordings have not established robust functionally distinct digit territories, three independently measurable depth signals or directed neural interactions. The latest measured-response experiment (D16-D14A) qualified the dominant depth-common field in **2/4** participants and the first spatial contrast in **0/4** under its frozen criteria. The planned calibration audit (D16-D14B) is therefore the appropriate next step, rather than a full GBB dynamical fit.
- **Scientific scope:** synthetic recovery with a known observation model is not structural identifiability or independent biological validation. The empirical branch identifies which measurements can support mechanistic inference before increasing model complexity.

## Current validation-status table

The two tracks run in parallel. **PASS** means the stated experiment met its criteria under its tested assumptions; **partial** means a restricted result, not a general validation; **not supported** means the tested claim did not meet its gate, not that the biology is absent. **Open** means no adequate completed result has been verified.

### A. Synthetic recovery of GBB mechanisms

| Stage | Scientific question | Current status |
|---|---|---|
| Architecture: context | Does external context bypass the intended dynamics? | Bypass identified; initialization-only context adopted. |
| Architecture: gate | Can persistence be recovered with a flexible gate? | Ambiguity identified; gate fixed to 1. |
| Timescale: positive | Can the model recover known differences in persistence? | **PASS** across seeds. |
| Timescale: intervention | Does prediction depend on the recovered timescales? | **PASS**. |
| Timescale: reversed | Does the recovered ordering reverse when the truth reverses? | **PASS 5/5**. |
| Timescale: flat | Does the model avoid inventing spatial differences? | Spatial collapse supported; global-bias criterion **3/5**. |
| Drive: D1/D2 | Can drive be separated from persistence and other bias paths? | Functional dependence established; sign ambiguity remained. |
| Drive: D8/D8c-long | Can drive sign, ordering and magnitude be recovered? | Sign/order **PASS**; approximately 2× scale ambiguity in flexible model. |
| D9a | Can drive magnitude be recovered from known neural trajectories? | **PASS**, matched latent model. |
| D9b | Can drive be recovered from noiseless CBV? | **PASS**, known observation model. |
| D10 | Does drive recovery survive observation noise? | **PASS** for tested matched nuisance classes, strengths through NRR 1.0, independent realizations. |
| D12 linear positive/null | Can directed linear interactions be recovered, without inventing absent links? | **PASS** under matched latent and noiseless-CBV conditions. |
| D13 nonlinear positive/null | Can directed nonlinear functions be recovered, without inventing absent links? | **PASS** under matched latent and noiseless-CBV conditions. |
| D14 forward model | Does the implementation reproduce the generator at its true parameters? | **PASS**, latent and CBV parity. |
| D14 joint latent | Can persistence, drive and interactions be recovered in the same fit? | **PASS 5/5** extended protocol; fixed 10k **2/5**. |
| D14 joint noiseless CBV | Can all three mechanisms be recovered after CBV filtering and sampling? | **PASS 5/5**; joint recovery through the known noiseless observation model. |
| D14 substitution controls | Does the model avoid replacing an absent mechanism with another? | **15/15 latent runs completed; quantitatively supportive** (five per control). CBV substitution controls open; no predefined global control gate recorded. |
| Production FastKAN | Does a more flexible nonlinear head preserve recovery? | **Open**; explicit RBF graph tested to date. |
| Structural mismatch | Does recovery survive a different underlying dynamical system? | **Open** for full GBB; restricted acquisition simulations below. |
| Independent biological evidence | Do estimates agree with measurements not used to fit them? | **Open**. |

Details: [interpretation and architecture](#interpretation), [timescale](#timescale), [drive](#drive), [joint recovery](#d14-joint), [CBV confirmation and controls](#d14-cbv).

### B. Individual anatomy, measurement resolution and empirical feasibility

| Stage | Scientific question | Current status |
|---|---|---|
| D15-I | Can individual S1 anatomy be localized automatically? | Feasible; atlas sensitivity and QC required. |
| D15-IIa–e | Are digit-specific functional regions reproducible across runs? | **Not supported** reliably in sub-07; nominal timing unverified. |
| D15-IIf | Does functional parcellation generalize to four other participants? | **Not supported**; abstention, absent overlap or negative held-out gains. |
| D15-IIg–j | Do acquisition-aware signals support recoverable dynamics? | Restricted measurement/simulation tests completed; empirical mechanistic inference not established. |
| D15-IIk A–F | Can timescales and directed links survive uncertain vascular filtering and mixing? | **Partial** in simulations; oracle recovery exceeds fixed assumptions; sensitivity and uncertainty remain limiting. |
| D16-A/B | Can cortical tissue and depth boundaries be estimated automatically? | Feasible in four participants; approximate depth, not histological layers. |
| D16-C/D0/D1 | Can anatomical depth fractions be mapped onto measured EPI voxels? | **PASS** numerical checks; expanded extraction completed. |
| D16-D2/D3 | Are separate depth signals estimable and reproducible? | Synthetic recovery possible; weak empirical extra depth gains. |
| D16-D4 | How many depth dimensions does the recording support? | Depth-common signal supported; one extra contrast weak/exploratory; no robust third dimension. |
| D16-D5/D6 | Do smaller anatomical territories improve independent spatial prediction? | All tested anatomical partitions feasible; individual functional territories not established. |
| D16-D7/D8 | Does regularized local depth variation improve spatial prediction? | Small exploratory gains, conditional on model and comparator. |
| D16-D9/D10 | Are discrete parcels or smooth spatial fields preferable? | Coarse spatial signal supported in restricted comparisons; added depth effects inconsistent. |
| D16-D11 | Can separate fields be recovered under realistic uncertainty? | No qualified components under the original recovery gate. |
| D16-D12 | Does a known input allow recovery of directed links? | Signal recovery 2/4; directed recovery 0/4 in primary simulation. |
| D16-D13/D13B | Can controlled inputs distinguish local responses from cross-field transmission? | Direct response recovery supported in simulations; cross/serial-response gate failed. |
| D16-D14A | Do independently sampled spatial views contain reproducible measured fields? | **C0 2/4; C1 0/4**; forecasting and directed/depth-model gate not met. |
| D16-D14B | Is weak C0 transfer due to scale mismatch or nonspecific tissue signals? | Diagnostic implementation ready; cohort result not verified. |
| Empirical GBB maps | Can stable, interpretable node and edge parameters be estimated from real CBV? | **Open**; measurement-resolution and independent replication gates precede fitting. |

Details: [D15 localization and functional validation](#d15), [D16 anatomical and measurement validation](#d16), [current decision and next steps](#roadmap).

## How to read the results

- **D14** refers to the matched GBB joint-mechanism benchmark. **D16-D14A/B** are later empirical observation-field tests, not repetitions of D14.
- CBV = cerebral blood volume; VASO = vascular-space-occupancy fMRI; EPI = echo-planar imaging; PSC = percent signal change. MAE and RMSE quantify error; CCC measures concordance (including scale and offset); AUROC assesses ranking, not calibrated detection at a chosen operating point.
- Held-out R² can be negative: here it indicates worse performance than the specified baseline. A positive gain is an increment over a named simpler model; it does not necessarily mean positive absolute R².
- The four empirical participants are from the same dataset. Spatial folds and time halves within a run are not equivalent to independent acquisitions or independent external replication. Synthetic replicates on participant-specific clocks and noise are not additional human participants.
- Three anatomical depth bands (superficial, middle, deep) and the number of *measurable* depth modes are different concepts. C is a depth-common mode; S/SD a superficial–deep contrast; M/MID a middle-depth contrast. In later field experiments C0 is the dominant depth-common field and C1 its first nonconstant spatial contrast. Earlier partition experiments use C1 for the one-territory common model; that label is not the later C1 field.

## Detailed results

The following numbered sections retain earlier mechanistic benchmarks and their numerical evidence, followed by the new D15–D16 experimental series and a consolidated roadmap.

<a id="interpretation"></a>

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

## 2. Validation ladder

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

The project has completed the isolated $\tau$, intrinsic-drive, D12 linear-interaction, and D13 nonlinear-interaction stages under controlled synthetic assumptions. D14 has completed the latent and noiseless-CBV joint positive benchmarks (5/5 each) and all 15 latent substitution-control fits. The latter support mechanism separation under the tested matched latent conditions; substitution controls through CBV observations remain open. In parallel, D15 and D16 evaluate the acquisition and empirical observation constraints before fitting real-data dynamics.

## 3. Architectural choices established by validation

Several present GBB architectural restrictions were not chosen only for convenience. They arose directly from failed or ambiguous identifiability experiments.

### 3.1 Do not inject unrestricted extractor context into every CfC step

An early timescale ablation compared two otherwise similar configurations:

- repeated H1/extractor context injected into the CfC dynamics at every recurrent step;
- extractor context used for initialization ($h_0$) but not repeatedly injected into the recurrent drive.

The repeated-context configuration could predict extremely well while recovering an essentially inverted timescale hierarchy. The initialization-only configuration preserved both predictive performance and timescale recovery.

This showed that a powerful recurrent context shortcut can let the network explain trajectories without using the intended persistence mechanism.

**Mechanistic policy:** for the validated mechanistic configuration, context may initialize the recurrent state, but it is not supplied as an unrestricted bypass at every CfC update.

### 3.2 Fix the CfC gate to $g=1$ for the mechanistic model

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

### 3.3 Protect intrinsic drive from alternative bias pathways

Early drive experiments demonstrated that an exported “drive” quantity could be strongly correlated with a latent hierarchy while other unrestricted paths carried the actual predictive role.

The later protected-drive design removes or constrains competing node-specific bias routes and places the explicit drive inside the nonlinear state update.

**Mechanistic policy:** an exported drive map is only interpreted when the architecture prevents obvious nuisance paths from representing the same constant forcing.

### 3.4 Anchor nonlinear edge functions at zero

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

<a id="timescale"></a>

## 4. Effective-timescale validation

### 4.1 Early context-path ablation

The initial flexible implementation showed an important failure mode:

> very high predictive accuracy can coexist with incorrect mechanistic parameter recovery.

When extractor context was repeatedly supplied to the recurrent drive, the model retained excellent prediction but the recovered $\tau$ hierarchy could be almost inverted.

When the context was restricted primarily to $h_0$, timescale recovery became strong while prediction remained excellent.

Representative corrected recovery included approximately:

- prediction correlation $\approx 0.9998$;
- resting-$\tau$ Pearson $r\approx0.992$;
- MAE $\approx0.25$ s in an early corrected run.

This experiment established the present context-routing policy.

### 4.2 Multi-seed timescale recovery

After removing the repeated-context shortcut, timescale ordering became reproducible across optimization seeds.

However, learned-gate behavior remained unstable, motivating the fixed-gate experiment.

### 4.3 Tau intervention sensitivity

Recovering a parameter map is not sufficient if prediction does not depend on it.

Across five seeds, interventions on the learned $\tau$ map produced large predictive effects:

- spatially uniformizing $\tau$ increased MSE by about **3.78× on average**;
- shuffling the same learned $\tau$ values across nodes increased MSE by about **6.97× on average**.

The effect occurred in every seed.

This closes an important loophole: the recovered timescale hierarchy is not merely a passive readout of some other latent structure. The node-specific spatial arrangement materially contributes to prediction.

### 4.4 A03 fixed-gate benchmark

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

### 4.5 Tau null and reversed falsification controls

Two falsification controls were then used.

#### Reversed hierarchy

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

#### Flat/null hierarchy

For the null control, the true spatial $\tau$ map was constant.

The originally pre-specified automatic criterion was not formally satisfied in every seed: 3/5 seeds met all automatic conditions because two seeds showed global mean biases of approximately $-0.520$ s and $-0.622$ s.

However, the spatial objective of the null control was strongly satisfied:

- learned spatial SD fell to approximately **3.5%** of the positive-control spatial SD on average;
- learned regional range fell to approximately **1.75%** of the positive-control regional range on average.

Thus the model did not invent a substantial regional hierarchy when no spatial hierarchy existed.

#### Tau conclusion

The transparent interpretation is:

> Spatial timescale identity is strongly recoverable and falsifiable under the controlled synthetic benchmark, while absolute global timescale calibration retains some uncertainty in the flat-map null condition.

This is stronger and more accurate than either calling the null an unconditional PASS or calling the entire tau stage a failure.

<a id="drive"></a>

## 5. Intrinsic-drive validation

The drive validation programme was intentionally longer because early experiments exposed several distinct gauges.

### 5.1 D1 — fixing tau does not solve the drive inversion

One hypothesis was that $\tau$ was absorbing the drive hierarchy.

In D1, $\tau$ was fixed to the exact ground-truth value.

The recovered drive remained strongly inverted.

Therefore the original drive problem was **not primarily caused by tau stealing the drive signal**.

### 5.2 D2 — explicit drive becomes functionally important but remains sign-reversed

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

### 5.3 D8 — protected sign/orientation architecture

The protected architecture constrained the sign relationship between drive and the modeled output pathway.

This removed the global sign ambiguity.

Across five seeds, signed spatial recovery became highly stable:

- Pearson $r$ approximately $0.993$–$0.996$;
- sign accuracy $=1.0$ in every seed.

However, prediction and absolute scale remained optimization dependent.

### 5.4 D8c-long — prediction convergence improves, scale gauge remains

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

## 6. D9 — generator-matched quantitative intrinsic-drive recovery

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

### 6.1 D9-0 — generator parity

The direct implementation reproduced the saved generator trajectories at approximately machine precision:

$$
\text{max absolute error}\sim3\times10^{-8}.
$$

Parity therefore passed before parameter recovery was interpreted.

### 6.2 D9a — latent-state drive recovery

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

#### D9a conclusion

$$
\boxed{
\text{When the latent dynamics are correctly specified, intrinsic drive is quantitatively identifiable.}
}
$$

### 6.3 D9b — noiseless CBV recovery

The fitted $d_i$ values generated neural trajectories which were then passed through the fixed true synthetic CBV observation model.

Drive remained essentially exactly recoverable.

Therefore the deterministic CBV transform itself does not destroy drive magnitude identifiability under matched assumptions.

#### D9 interpretation

The approximately two-fold scale distortion seen in D8 is therefore best explained by gauge freedom in the more flexible architecture, rather than by a fundamental inability of the underlying trajectories or CBV transform to identify $d_i$.

## 7. D10 — observation-noise robustness of intrinsic drive

**Status: CLOSED for matched-generator, temporally varying observation nuisance**

D10 preserved the validated underlying neural trajectories and added observation nuisance after generation. This isolates measurement-noise robustness from changes in the latent dynamics.

Noise-to-reference ratio (NRR) was defined using nuisance RMS relative to the demeaned CBV signal RMS.

### 7.1 D10F full-mixture noise-strength curve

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

### 7.2 Noise-component attribution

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

### 7.3 Independent noise realizations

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

#### D10 conclusion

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

## 8. D12 — sparse directed linear interaction recovery

**Status: CLOSED / PASS**

D12 tested whether the GBB/CfC architecture can recover a sparse signed directed linear interaction graph.

### 8.1 Benchmark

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

### 8.2 Oracle parity

Maximum discrepancies between matched benchmark generation and the actual GBB/CfC implementation were approximately:

$$
2.997\times10^{-8}
$$

for latent trajectories and

$$
2.972\times10^{-8}
$$

after noiseless CBV observation.

### 8.3 Positive recovery

Five latent-state seeds and five noiseless-CBV seeds recovered the known graph essentially exactly, including:

- topology;
- direction;
- sign;
- absolute interaction strength.

### 8.4 Zero-network control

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

#### D12 conclusion

> Under matched controlled synthetic conditions, GBB quantitatively recovers sparse signed directed linear model interactions, including topology, direction, sign and absolute strength, while recovering approximately zero interaction structure when the true network is absent. This survives the deterministic CBV observation transform and implementation inside the actual GBB/CfC architecture.

D12 does not establish anatomical or real-world causal connectivity.

## 9. D13 — sparse directed nonlinear interaction-function recovery

**Status: CLOSED / PASS**

D13 generalized D12 from scalar linear weights to complete nonlinear edge-local interaction functions.

### 9.1 Explicit anchored Gaussian-RBF graph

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

#### Important scope statement

This is **not yet the unrestricted production FastKAN graph**.

The explicit RBF parameterization was intentionally used first because it provides a well-defined per-edge nonlinear function with fewer normalization and gauge ambiguities.

D13 therefore validates the nonlinear interaction concept under this constrained, interpretable formulation.

### 9.2 Why function-space evaluation is primary

Raw RBF coefficients can be non-unique because correlated basis functions may produce almost identical realized functions.

The primary evaluation is therefore in function space:

- edge topology;
- edge-function correlation;
- function RMSE;
- Lin's CCC;
- local gain at $z=0$;
- nonedge function energy.

Coefficient RMSE is retained as a secondary diagnostic only.

### 9.3 Positive latent recovery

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

### 9.4 Positive noiseless-CBV recovery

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

### 9.5 Zero-function controls

#### Latent null

Across five seeds:

- function RMSE $\approx3.03\times10^{-5}$;
- worst maximum edge RMS $\approx9.83\times10^{-5}$;
- zero functions exceeded $10^{-3}$.

#### Noiseless-CBV null

Across five seeds:

- function RMSE $\approx3.05\times10^{-5}$;
- worst maximum edge RMS $\approx1.21\times10^{-4}$;
- zero functions exceeded $10^{-3}$.

#### D13 conclusion

> Under matched controlled synthetic conditions, the GBB architecture recovers sparse directed nonlinear interaction functions $f_{ij}(z)$, including topology, direction, functional shape and local gain, from both latent dynamics and noiseless CBV observations, while recovering effectively zero functions when the true network is absent.

D13 validates the **explicit anchored Gaussian-RBF interaction module**, not yet the unrestricted production FastKAN graph.

<a id="d14-joint"></a>

## 10. D14 — joint recovery of $\tau_i$, $d_i$, and $f_{ij}$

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

### 10.1 D14 architecture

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

### 10.2 D14 benchmark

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

### 10.3 D14 oracle parity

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

### 10.4 D14 acceptance criteria

#### Tau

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

#### Drive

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

#### Nonlinear graph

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

## 11. D14 fixed-10k latent positive experiment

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

### 11.1 Node and function recovery in the passing fits

The source report provides the following detailed metrics for seeds 1 and 3. A dash means not reported in the original document, not zero.

| Metric | Seed 1 | Seed 3 |
|---|---:|---:|
| τ Pearson r | 0.999994 | 0.999987 |
| τ MAE (s) | 0.00114 | 0.00206 |
| τ slope | 0.99810 | — |
| τ CCC | 0.999992 | 0.999979 |
| Drive Pearson r | 0.999997 | 0.999997 |
| Drive MAE | 0.000304 | 0.000305 |
| Drive slope | 0.99837 | — |
| Drive CCC | 0.999996 | — |
| Drive sign accuracy | 1 | 1 |
| AUROC / AUPRC / precision@K / recall@K | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 |
| Edge function r | 0.999605 | 0.999590 |
| Edge function CCC | 0.999557 | — |
| Edge function RMSE | 0.001964 | 0.001968 |
| Nonedge RMS | 0.000479 | 0.000955 |

### 11.2 Five-seed acceptance

| Seed | Tau | Drive | Graph | Global | Edge-function RMSE | Nonedge RMS |
|---|---|---|---|---|---:|---:|
| 1 | PASS | PASS | PASS | **PASS** | 0.001964 | 0.000479 |
| 2 | PASS | PASS | FAIL | FAIL | 0.00201809 | 0.000484 |
| 3 | PASS | PASS | PASS | **PASS** | 0.001968 | 0.000955 |
| 4 | PASS | PASS | FAIL | FAIL | 0.00200594 | 0.000704 |
| 5 | PASS | PASS | FAIL | FAIL | 0.000954 | 0.001111 |

**Global result: 2/5.** Seed 2 passed the topology, direction, sign, correlation, CCC, gain and nonedge tests but exceeded the true-edge function RMSE limit (0.002) by approximately 0.9%; seed 4 exceeded it by approximately 0.30%. Seed 5 passed the true-edge function RMSE test but exceeded the nonedge RMS limit of 0.001. These classifications remain failures under the frozen rule, even though the recovered quantities were close to ground truth.

## 12. D14 latent positive results

**Global result: 5/5 PASS.** All five initializations met every criterion in Section 10.4 in the same fit. The extended experiment repeated all five seeds on the same matched benchmark and subject split. Only the optimization protocol changed.

### 12.1 Protocol and model selection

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

### 12.2 Prediction and node recovery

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

### 12.3 Directed interaction recovery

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

### 12.4 Interpretation

The increase from 2/5 to 5/5 shows that the original failures were sensitive to the optimization protocol. The experiment does not isolate the contributions of additional Adam updates, state selection and L-BFGS refinement, or establish that 20,000 steps are necessary.

These five fits test sensitivity to initialization on one generated system and one split. They do not sample five different networks. Recovery of the realized functions does not establish uniqueness of the RBF coefficients or of the joint solution. Direct observation of latent activity also leaves open how much information survives haemodynamic filtering and downsampling.

<a id="d14-cbv"></a>

## 13. D14 — Joint recovery through noiseless CBV and substitution controls

### 13.1 Latent positive multi-seed recovery — complete

The extended protocol passed 5/5 under unchanged recovery criteria. Sections 11 and 12 retain both protocols for comparison.

### 13.2 Noiseless-CBV joint recovery — complete, 5/5 PASS

**Global result: 5/5 PASS under the frozen criteria in Section 10.4.** This positive benchmark estimates all three mechanism families jointly from 48 noiseless CBV samples per node per run, with known observation kernels, amplitudes and stimulus inputs. It uses the matched 18-node, eight-edge benchmark (54 training runs, 18 held-out runs from synthetic subject 001). The forward transform is implemented separately from the trainable mechanisms. All five seeds share the same generator and split; the five fits assess initialization robustness, not five independent generated systems or independent human participants.

#### Protocol, convergence and implementation parity

Seed 1 was fitted on Windows. Seeds 2–5 were fitted concurrently on one RunPod RTX A5000 using the fast engine (split seed 1; d14_late_piecewise; base learning rates 0.005 / 0.005 / 0.01 for τ / drive / RBF). The adaptive protocol allowed 5,000–20,000 Adam steps, with checks every 500 steps, patience 3 and an L-BFGS budget of 300. All five reached 20,000 Adam steps; none declared early convergence. Best Adam states were selected by normalized training loss, then refined using L-BFGS. Scientific acceptance was evaluated separately from optimizer stopping.

| Seed | Selected Adam step | Adaptive anneal step | Best normalized Adam loss | Final acceptance |
| --- | --- | --- | --- | --- |
| 1 | 20000 | 19001 | 1.710950e-07 | PASS |
| 2 | 19936 | 15501 | 1.011157e-07 | PASS |
| 3 | 19587 | 15001 | 5.138760e-08 | PASS |
| 4 | 19572 | 14501 | 5.235757e-08 | PASS |
| 5 | 19449 | — | 1.534973e-07 | PASS |

A dash indicates no adaptive anneal step was recorded. The selected Adam step is not the final L-BFGS iteration count.

Oracle generator parity passed for latent and CBV trajectories. For each of the four RunPod seeds, fast/reference forward and gradient parity also passed at unperturbed and perturbed settings (forward maximum differences 0; gradient discrepancies on the order of 10⁻¹⁵ or smaller). The four completion markers and the recorded hashes of their archived output files were verified against the archive. RunPod results record commit 4b23bcf7d535f8d09b4fbb527c06d3d229be07bb; the supplied seed-1 summary is included separately, not covered by the RunPod completion hashes. Per-job elapsed times ranged from 19,144 to 20,392 seconds (5.32–5.66 hours); the jobs ran concurrently, not serially.

#### Prediction and node parameter recovery

The MSE values are unnormalized errors on the synthetic CBV observations. The errors below are final results after refinement, not the Adam stopping criterion.

| Metric | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train MSE | 6.54460786e-09 | 3.84888822e-09 | 1.93674632e-09 | 1.95859766e-09 | 5.2848716e-09 |
| Held-out MSE | 6.15704451e-09 | 3.63838692e-09 | 1.83254719e-09 | 1.8427981e-09 | 5.73845998e-09 |
| Oracle latent maximum absolute error | 3.08739437e-08 | 3.08739437e-08 | 3.08739437e-08 | 3.08739437e-08 | 3.08739437e-08 |
| Oracle CBV maximum absolute error | 3.03998066e-08 | 3.03998066e-08 | 3.03998066e-08 | 3.03998066e-08 | 3.03998066e-08 |
| τ Pearson r | 0.999999997787 | 0.999999996312 | 0.999999997336 | 0.999999997770 | 0.999999995028 |
| τ MAE (s) | 7.83762299e-05 | 7.56884427e-05 | 8.91770214e-05 | 9.45990564e-05 | 0.000115650369 |
| τ RMSE (s) | 9.4547492e-05 | 0.000101526734 | 0.000101607327 | 0.000110263065 | 0.0001365297 |
| τ CCC | 0.999999993758 | 0.999999992803 | 0.999999992791 | 0.999999991511 | 0.999999986984 |
| τ regression slope | 1.000018916910 | 0.999988647336 | 1.000001717380 | 1.000004552270 | 0.999974112346 |
| Drive Pearson r | 0.999999124238 | 0.999999784842 | 0.999999864019 | 0.999999856625 | 0.999999654404 |
| Drive MAE | 0.000174815739 | 0.000151613716 | 0.000179555321 | 0.000189469518 | 0.000350825409 |
| Drive RMSE | 0.000243269193 | 0.000174230049 | 0.00019313026 | 0.00020513297 | 0.000391343599 |
| Drive CCC | 0.999998952987 | 0.999999462623 | 0.999999340898 | 0.999999256479 | 0.999997296856 |
| Drive regression slope | 0.999809347113 | 0.999221975047 | 1.001020221837 | 1.001089289905 | 1.002170177679 |
| Drive sign accuracy | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Median held-out MSE = 3.6384e-09; median τ MAE = 8.9177e-05 s; median drive MAE = 1.7956e-04. All five τ and drive criteria groups passed, including 100% recovery of drive signs. Worst τ MAE was 1.1565e-04 s and worst drive MAE was 3.5083e-04, both well below the specified limits.

#### Directed nonlinear interaction recovery

All five seeds achieved AUROC, AUPRC, precision@8, recall@8 and orientation-sign accuracy of 1.0. The top-eight scores use the known true edge count, not a prospectively calibrated detection threshold. The realized functions are evaluated on a 221-point grid over [−0.85, 0.85].

| Metric | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edge AUROC | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Edge AUPRC | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Precision@8 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Recall@8 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Edge-function Pearson r | 0.999892608846 | 0.999772440749 | 0.999618406882 | 0.999625449877 | 0.999829335903 |
| Edge-function CCC | 0.999879608957 | 0.999770339977 | 0.999585468396 | 0.999590946636 | 0.999795090136 |
| Edge-function RMSE | 0.001024391433 | 0.001414585184 | 0.001899800533 | 0.001887172510 | 0.001335973318 |
| Minimum true-edge function r | 0.999844047012 | 0.999351768957 | 0.999645177305 | 0.999654979431 | 0.999700786168 |
| Local gain Pearson r | 0.999996360234 | 0.999965195265 | 0.999990190275 | 0.999989395220 | 0.999963977046 |
| Local gain slope | 1.000589896629 | 0.999505752338 | 1.004392816684 | 1.004140491822 | 1.000625826336 |
| Orientation-sign accuracy | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Nonedge function RMS | 0.000745064312 | 0.000476787198 | 0.000348366738 | 0.000319665185 | 0.000591347948 |
| Reverse-edge function RMS (mean) | 0.000312677831 | 0.000232587376 | 0.000246340180 | 0.000324379414 | 0.000352121650 |
| True-edge coefficient RMSE | 0.01480446914 | 0.02204308537 | 0.02867529474 | 0.02846098619 | 0.02067617993 |

Median edge-function RMSE = 0.0014145852; median nonedge RMS = 0.0004767872. The largest edge RMSE (0.0018998005, seed 3) is approximately 5.0% below the 0.002 limit, while the largest nonedge RMS (0.0007450643, seed 1) is below the 0.001 limit. Coefficient error is reported for completeness; function-level recovery remains the primary target.

An additional descriptive audit of the archived realized-function arrays for RunPod seeds 2–5 found a true-edge RMS range of 0.025508–0.122455, a smallest recovered true-edge RMS of 0.025484 and a largest recovered nonedge RMS of 0.002386. Thus the weakest recovered true edge exceeded the strongest recovered spurious edge by about 10.7-fold in these four fits. This absolute separation complements the perfect edge-ranking metrics. It does not establish a general threshold for empirical or noisy data.

**Interpretation:** joint recovery survives deterministic CBV filtering and downsampling in all five initializations on this matched benchmark. The result is stronger than latent recovery alone but does not establish recovery with unknown haemodynamics, noise, different neural systems, or unknown physiological inputs. The latent–CBV comparison is not a pure optimizer-controlled ablation because the optimization protocols differ. Neither recovery of estimated time constants to submillisecond numerical error nor fine-scale function recovery should be interpreted as physical temporal resolution of fMRI or proof of a globally unique inverse.

### 13.3 Network-null mechanism-substitution control — five latent runs completed

Truth: $f_{ij}(z)=0$ for every directed connection, while $\tau$ remains heterogeneous (1.7–4.3 s) and $d$ remains heterogeneous (−0.24 to 0.24). The question is whether absent interactions are spuriously used to compensate for node parameters.

All three substitution-control families used direct latent trajectory observations, five seeds each, the reference engine at the recorded commit above, and the same 18-node benchmark structure and split. Their optimization protocol used 8,000–20,000 Adam steps with adaptive annealing disabled and a 300-iteration L-BFGS budget. The control summaries do not define a formal global acceptance gate; completion and quantitative control outcomes are reported instead of reusing positive-case correlation criteria for constant/null truths.

| Seed | Held-out MSE | τ MAE (s) | Drive MAE | Network function RMS | Worst edge RMS | Maximum absolute function | Edges RMS > 0.001 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1153853e-09 | 5.0852030e-05 | 1.3880471e-04 | 2.7679259e-04 | 8.2593821e-04 | 3.4923707e-03 | 0 |
| 2 | 1.7308338e-09 | 6.0755722e-05 | 1.7270528e-04 | 3.1447541e-04 | 1.1435334e-03 | 4.8334864e-03 | 2 |
| 3 | 1.6850501e-09 | 6.7141216e-05 | 2.0199153e-04 | 3.4168520e-04 | 1.1670855e-03 | 4.4103900e-03 | 1 |
| 4 | 1.3085109e-09 | 6.0217003e-05 | 1.8403545e-04 | 2.9011677e-04 | 9.6076390e-04 | 3.9066672e-03 | 0 |
| 5 | 3.1017368e-09 | 9.1227482e-05 | 2.1910575e-04 | 4.4959470e-04 | 1.3056546e-03 | 5.2963885e-03 | 7 |

Median network function RMS = 0.0003144754; median worst-edge RMS = 0.0011435334; largest edge RMS across seeds = 0.0013056546. No edge exceeded RMS 0.01 in any fit, while 10 edge estimates across five fits exceeded RMS 0.001 (0, 2, 1, 0, 7 respectively). These are descriptive threshold counts, not a calibrated false-positive rate. Median τ MAE = 6.0756e-05 s and median drive MAE = 1.8404e-04. The null interaction structure was recovered to small residual magnitudes without materially degrading the node parameters under the tested conditions.

### 13.4 Drive-null mechanism-substitution control — five latent runs completed

Truth: $d_i=0$ in every node, while $\tau$ and the eight nonlinear interactions remain heterogeneous. The model should not invent drive to absorb recurrent network structure.

| Seed | Held-out MSE | τ MAE (s) | Drive MAE | Maximum absolute drive | Edge RMSE | Nonedge RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.0391986e-11 | 4.5662989e-06 | 9.0842812e-07 | 3.5673081e-06 | 1.4402211e-04 | 1.1427211e-04 |
| 2 | 1.7656070e-11 | 4.7411849e-06 | 8.1673477e-07 | 1.6648386e-06 | 1.6061628e-04 | 9.8612170e-05 |
| 3 | 1.8459512e-11 | 4.5551612e-06 | 8.1543798e-07 | 1.7002328e-06 | 6.1070192e-05 | 1.0340052e-04 |
| 4 | 1.6964011e-11 | 5.0798478e-06 | 9.5393316e-07 | 3.6812391e-06 | 1.6090754e-04 | 9.7231163e-05 |
| 5 | 1.7101183e-11 | 5.0944322e-06 | 7.3859860e-07 | 2.3873240e-06 | 1.3551902e-04 | 9.4650199e-05 |

Median drive MAE = 8.1673e-07, and the largest absolute estimated drive across all seeds = 3.6812e-06. All five fits recover the eight true edges with AUROC, AUPRC, precision@8, recall@8 and orientation-sign accuracy of 1.0. The median τ MAE was 4.7412e-06 s. Correlation with zero truth and sign recovery for near-zero values are not suitable acceptance criteria here; absolute errors and recovery of the remaining true mechanisms are the relevant measures.

### 13.5 Flat-tau mechanism-substitution control — five latent runs completed

Truth: $\tau_i=3$ s for every node, while $d$ and the eight nonlinear interactions remain heterogeneous. The model should not manufacture spatial τ structure to absorb drive or graph effects.

| Seed | Held-out MSE | τ MAE (s) | τ SD (s) | Maximum absolute τ error (s) | Drive MAE | Edge RMSE | Nonedge RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.9786478e-09 | 7.4646845e-05 | 5.4762870e-05 | 1.6755842e-04 | 2.9053817e-05 | 1.8623874e-03 | 2.8310633e-04 |
| 2 | 1.7539809e-09 | 6.7517162e-05 | 2.9723751e-05 | 1.2230519e-04 | 3.6663880e-05 | 1.7383719e-03 | 2.6493416e-04 |
| 3 | 2.0446314e-09 | 7.4720765e-05 | 4.0626458e-05 | 1.2052244e-04 | 4.6466029e-05 | 1.7553393e-03 | 3.3769052e-04 |
| 4 | 2.3935657e-09 | 8.6689872e-05 | 5.2978861e-05 | 2.6573770e-04 | 5.6519306e-05 | 1.9038679e-03 | 3.3970741e-04 |
| 5 | 2.7183270e-09 | 9.0592690e-05 | 5.5739444e-05 | 2.3057217e-04 | 4.7915554e-05 | 8.4006469e-04 | 4.5052770e-04 |

Median τ MAE = 7.4721e-05 s; median estimated τ SD = 5.2979e-05 s. The maximum absolute τ error across all nodes and seeds was 2.6574e-04 s. All five fits preserve perfect drive sign accuracy and perfect edge AUROC, AUPRC, precision@8, recall@8 and orientation-sign accuracy. The near-constant τ estimates support the intended control; correlation with constant τ truth is not defined or not informative.

### D14 closure assessment

| Experiment | Outcome | Scope |
|---|---|---|
| Extended joint latent positive | **5/5 PASS** | Matched generator, shared split. |
| Joint noiseless-CBV positive | **5/5 PASS** | Known observation and input model; shared generator and split. |
| Network-null, drive-null, flat-τ | **15/15 completed; quantitatively supportive** | Five latent fits per control; absent mechanisms remain close to their substituted truths while remaining mechanisms are accurately recovered. No predefined global control gate recorded. |
| Substitution controls through CBV observations | **Open** | Repeat the three controls with CBV filtering and sampling, followed by observation noise and haemodynamic mismatch when warranted. |

The supplied control arrays were checked against their corresponding ground-truth τ and drive arrays, reproducing the reported MAEs. These results support practical joint recovery and resistance to parameter substitution under the tested matched conditions. They do not prove global structural identifiability, fully validate the production FastKAN head, establish noise/mismatch robustness of the joint model, or demonstrate neural recovery from measured human CBV. The CBV positive confirmation is complete; substitution-control evidence at the CBV observation level and prospectively specified control acceptance thresholds remain open.

## 14. Production FastKAN scope

The project originally envisioned FastKAN as the flexible nonlinear coupling head.

The current validation evidence must be described carefully:

- D12 validates an explicit linear graph embedded in the actual GBB/CfC architecture.
- D13 validates an explicit anchored Gaussian-RBF nonlinear graph embedded in the actual GBB/CfC architecture.
- D14 currently uses the same explicit anchored RBF formulation.

Therefore the project has **not yet demonstrated full identifiability of the unrestricted production FastKAN graph**.

This distinction is deliberate rather than a defect in the validation sequence.

The explicit graph was chosen first so that topology, direction, sign, function shape, and mechanism substitution could be tested without additional normalization / mixing gauges.

A future FastKAN-specific validation should ask whether the increased flexibility preserves the same function-level recoverability.

## 15. Software and repository verification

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
- synthetic recovery supports practical recovery under defined assumptions; structural identifiability requires separate analysis.

All three are required, but they answer different questions.

D15 and D16 also use stage-specific synthetic tests, geometry checks, audit reports, and provenance hashes. These validate the implemented checks, not the biological interpretation of the resulting masks or components.

<a id="d15"></a>

## 16. D15 — Individual S1 localization and acquisition-aware functional validation

**Objective:** replace participant-specific geometric constraints with reproducible subject-native anatomical priors, then establish whether the recorded data justify functional subdivisions or dynamical estimation.

Dataset: Dresbach 7T sensorimotor VASO/CBV dataset, OpenNeuro ds005238. Sub-07 was used for development; sub-05, sub-06, sub-09 and sub-10 formed the subsequent cross-participant development cohort. Whole-head anatomy was available for these five participants; other slab-only cases were not eligible for the original registration workflow.

### 16.1 D15-I — Atlas-constrained anatomical localization

The Windows-native workflow uses paired inversion contrast, constrained whole-head-to-template and slab registration, an estimated cortical ribbon, and Jülich-Brain probabilistic maps of areas 3a, 3b, 1 and 2. Jülich is mandatory; the O'Neill digit probability maps (D2–D4) are an optional regional prior. Atlas probability and distance can weight candidate selection rather than impose an absolute atlas border. A bounded search margin restricts leakage; near-border evidence can justify selection, but uncertain evidence must permit abstention.

Sub-07, core 0.20, margin 3 mm, minimum component volume 1 mm³:

| Candidate | Components | Superficial voxels | Middle voxels | Deep voxels |
|---|---:|---:|---:|---:|
| Jülich only | 32 | 7,210 | 8,695 | 6,668 |
| Jülich + regional digit prior | 8 | 2,635 | 3,442 | 2,759 |

Deterministic reruns yielded Dice 1.0 and zero depth MAE within each prior. Between priors, Dice was **0.4610**, band Dice 0.4520 / 0.4243 / 0.4561 and depth MAE 0.01342 within overlap. Thus repeatability is not evidence that atlas choice is inconsequential. The subsequent Jülich-only analysis avoids treating the narrower prior as validated in every individual. These candidate masks require QC; D15's depth proxy was not yet a validated equivolumetric depth estimate.

### 16.2 D15-IIa–e — Functional localizers, wider search and Bayesian components

The single-parent sub-07 pilot mapped 298 superficial, 466 middle, and 344 deep EPI voxels. Mean framewise displacement was 0.1206 mm with no censored frames in run 1. Nominal stimulus timing was not verified against actual triggers.

Run 1 CBV digit betas (PSC, exploratory):

| Depth | D2 | D3 | D4 |
|---|---:|---:|---:|
| Superficial | 0.05988 | −0.08923 | −0.22426 |
| Middle | 0.32122 | 0.009265 | −0.13667 |
| Deep | 0.39310 | −0.18008 | −0.05951 |

The two-run audit reproduced the GLM exactly and independently reconstructed the CBV time series (correlations approximately 0.9982–0.9993 against the pipeline). Nevertheless, in-sample task R² was only 0.01954 and 0.01972; cross-run R² was −0.0337 and −0.0371 at nominal onset. PC1 accounted for 78.6% and 80.2% of three depth signals before task regression. Task-regressed AR(1) prediction gains were low (0.01690 and 0.00167 across directions), and digit-demeaned voxel-map correlations were 0.233 for bright/BOLD and −0.0103 for CBV. A timing-offset sweep did not justify choosing a new timing from these same runs.

D15-IIb tested the expanded Jülich search region. D15-IIc applied Bayesian Markov-random-field digit labeling with an unassigned class; D15-IId audited timing and VASO correction; D15-IIe added component selection, bootstrap stability and QC. The two runs did not provide a robust common digit-specific solution. A wider search and spatial smoothing do not themselves resolve poor functional reproducibility.

### 16.3 D15-IIf — Four-participant validation

The initial combined-prior analysis had complete scores for sub-05 and sub-10, abstention for sub-06, and registration failure for sub-09. The later Jülich-only analysis completed anatomical processing of all four. Functional component selection could legitimately abstain.

| Participant | Selected components in the two halves (Jülich only) | Anatomical ribbon CBV depth gain |
|---|---:|---:|
| sub-05 | 0 / 1 | −0.02404 |
| sub-06 | 0 / 0 | +0.0009064 |
| sub-09 | 0 / 0 | −0.002435 |
| sub-10 | 1 / 1 | −0.01361 |

Sub-10's selected labels differed (D2/D3 Dice 0); held-out selected-model CBV R² was −0.09411 and depth gain −0.04771. No participant established reproducible D2 and D3 territories in both halves. Missing scores owing to abstention are not numerical zeros and are not omitted when counting eligibility.

**Interpretation:** anatomical localization is feasible. A functional digit map suitable for defining GBB nodes is not yet demonstrated in these scans. Analysis based on nominal stimulation timing remains exploratory.

### 16.4 D15-IIg–j — Acquisition-aware dynamical evaluation

These experiments preserved the observed time grid, censoring, motion, bright/nulled timing and interpolation rather than assuming an idealized neuronal time series. They compared empirical forecasts and simulated recovery against simple/common-input alternatives, with independent simulation draws and held-out participants for calibration where applicable.

D15-IIh specifically audited temporal interpolation. The observed one-step BOLD comparison statistic was 0.426, 0.231, 0.417 and 0.362 (sub-05/06/09/10), versus 0.022, −0.065, 0.015 and 0.007 for the mean of the pre/post bright comparisons. The corresponding CBV values were −0.014, −0.003, −0.035 and −0.020. The observed interpolation-minus-bright advantage exceeded the shuffle upper bound in 3/4 participants. These descriptive comparisons caution against interpreting interpolation-induced predictability as latent persistence.

D15-IIi tested classification of discrete simulated timescales (0.5, 2 and 8 s) and edge strengths (−0.65, 0, +0.65); the replication used 200 training and 300 test draws per cell. At amplitude 0.5 the matched CBV branch had τ MAE 0.37917 s and edge AUROC 0.93659; changing the mixing reduced edge AUROC to 0.59583 (τ MAE 0.76306 s). The latent matched comparator reached τ MAE 0.03083 s and AUROC 0.98958.

D15-IIj challenged recovery with common-input alternatives and observation mismatch. Over seeds 1510 and 251210, none of 108 model/channel/scenario/amplitude comparisons passed the screen in both seeds. At amplitude 0.5 in the stress scenario, the random-nuisance CBV model had mean edge AUROC 0.58605, AUROC versus common input 0.55794, τ MAE 1.40919 s and sensitivity 0.02441. The fixed CBV model had corresponding values 0.54482, 0.52470, 1.38665 s and 0.05371. These low operating-point sensitivities motivated the subsequent oracle analysis.

The critical distinction is between predicting measured CBV and identifying a latent neural network through an unknown haemodynamic transform. Shared fluctuations, observation mixing and limited time resolution can mimic directed dependence. These analyses motivated D15-IIk oracle and nuisance-marginalization experiments; they did not authorize empirical directed parameter maps.

### 16.5 D15-IIk A–F — Recovery bounds under uncertain acquisition

These are **simulations**, not fits of GBB's full nonlinear model to the four participants. Participant-specific acquisition information and noise are used to evaluate a restricted dynamical recovery problem with known simulated truth.

**A — Oracle versus fixed assumptions.** The stress replication used 200 replicates, seed 251211, 15-point grid, amplitude 0.5. Full-duration scores, aggregated across four participant acquisition settings:

| Model | Edge AUROC | AUROC vs common input | Direction accuracy | Sign accuracy | τ MAE (s) | Interval coverage | Sensitivity | Common-input FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle | 0.82533 | 0.75750 | 0.87313 | 0.99688 | 0.55435 | 0.91089 | 0.11219 | 0.001875 |
| Fixed assumptions | 0.54301 | 0.56318 | 0.52281 | 0.50125 | 4.80467 | 0.01696 | 0.02063 | 0.01000 |

The no-information baseline τ MAE was 1.68348 s; the oracle interval width averaged 2.12029 s. Even under oracle knowledge, conservative edge detection was insensitive. The finer grid improved interval calibration without solving separation from common input.

**B/C — Joint estimation and marginalization.** Known haemodynamic scale and known voxel mixing were tested separately and together. On the matched stress simulation of D15-IIk-C (true haemodynamic scale 2.45), oracle τ MAE was 0.56003 s, compared with 0.69150 s when geometry alone was known, 0.56638 s when haemodynamics alone were known, 0.69285 s jointly, and 2.99352 s when mixing was ignored. The joint model gave edge AUROC 0.81002, common-input AUROC 0.74427, and coverage 0.97433 at mean interval width 3.47085 s. The strong τ–haemodynamic trade-off (r ≈ −0.70 for joint estimation) means high coverage should not be confused with precise recovery.

**C2/D/E — Continuous geometry, calibrated priors and sensitivity.** Off-grid mixing challenges and quadrature refinements tested robustness to discrete assumptions. In the C2 refined challenge (draw 1, haemodynamic scale 2.25), continuous mixing yielded τ MAE 0.75134 s and edge AUROC 0.73594, compared with 0.78291 s and 0.71293 for discrete C. In the E refined clean comparison, the existing D model achieved τ MAE 0.75161 s, coverage 0.95313 and edge AUROC 0.73531; the population prior gave 0.76258 s, 0.95089 and 0.74420. This does not establish a consistently superior subject-specific prior.

**F — Geometry information and number of runs.** Exact, projected, learned and population mixing models were compared under clean and combined mismatch; the table uses the exact geometry branch (not necessarily exact vascular parameters). One run is the primary acquisition regime; two/three runs denote simulated additional observations.

| Scenario | Runs | τ MAE (s) | Edge AUROC | AUROC vs common input | Coverage | Interval width (s) | Sensitivity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct, clean | 1 | 0.54844 | 0.80981 | 0.73495 | 0.89844 | 2.00450 | 0.15820 |
| Direct, combined | 1 | 0.68550 | 0.74910 | 0.66068 | 0.92634 | 2.67763 | 0.04688 |
| Direct, combined | 3 | 0.39159 | 0.89252 | 0.83972 | 0.87612 | 1.41011 | 0.38672 |
| Joint, combined | 1 | 0.76549 | 0.74807 | 0.66284 | 0.97433 | 3.78316 | 0.05273 |
| Joint, combined | 3 | 0.57754 | 0.88989 | 0.83588 | 0.95982 | 2.65569 | 0.37305 |
| Joint, independent simulation replication | 1 | 0.73050 | 0.75706 | 0.67728 | 0.97545 | 3.79978 | 0.05664 |

The one-run joint combined model had common-input FPR 0, but only 5.27% sensitivity. Multiple runs improved recovery in simulation, while uncertainty was substantial. These results motivated improving and calibrating the physical observation model rather than treating an unconstrained three-depth neural graph as identifiable.

<a id="d16"></a>

## 17. D16 — From anatomical depth to measurable degrees of freedom

D16 uses the same four participants. Its objective is to determine the measurement-supported spatial/depth representation **before** fitting GBB dynamics. All gains and gates are conditional on the specified extraction, nuisance model, geometry and split. Repeated analyses of these four recordings are exploratory.

### 17.1 D16-A/B — Tissue segmentation and cortical depth

Paired inversion anatomical contrast and mandatory atlas support automated tissue segmentation. Native-slab depth is estimated using a volumetric boundary-aware, approximately equivolumetric procedure. It represents relative depth, not correspondence to six histological layers; segmentation, topology and boundaries still need visual QC.

| Participant | Valid ribbon voxels | Superficial | Middle | Deep | Stable fraction | Median thickness (mm) |
|---|---:|---:|---:|---:|---:|---:|
| sub-05 | 14,681 | 4,674 | 5,053 | 4,954 | 0.95280 | 2.63789 |
| sub-06 | 10,604 | 4,075 | 3,365 | 3,164 | 0.92541 | 2.90275 |
| sub-09 | 15,600 | 5,166 | 5,356 | 5,078 | 0.94250 | 2.42318 |
| sub-10 | 11,107 | 3,736 | 3,705 | 3,666 | 0.94346 | 3.05349 |

Native slab spacing was approximately 0.5 mm isotropic. D16–D15 overlap Dice was 0.95808, 0.82460, 0.94523 and 0.98472; the minimum shift Dice for the same participants was 0.82324, 0.72260, 0.70166 and 0.73661. D15 itself is not a segmentation ground truth. Stability reflects sensitivity to tested perturbations, not measured anatomical accuracy.

### 17.2 D16-C/D0/D1 — Observation geometry and expanded functional extraction

The anatomical masks and cortical-depth fractions are integrated into native EPI voxels with subvoxel sampling. The mixing matrix M describes geometric depth contribution, not the complete physiological point-spread or vascular mixing operator.

| Participant | Initial M shape | Condition number | Expanded EPI samples | Retained time frames |
|---|---|---:|---:|---:|
| sub-05 | 1907 × 3 | 1.62536 | 3,718 | 197 |
| sub-06 | 1931 × 3 | 1.68749 | 2,696 | 196 |
| sub-09 | 2086 × 3 | 1.64556 | 4,045 | 197 |
| sub-10 | 1387 × 3 | 1.41272 | 2,691 | 197 |

All initial matrices had rank three. Subvoxel quadrature agreement MAE was approximately 0.0116–0.0153. Coverage was unequal by depth in the initial extraction, motivating D0 coverage auditing and D1 expanding the valid EPI sample support. D1 retained motion, clock, and bright/nulled signals and replayed raw extraction. Full rank permits an algebraic fit, but does not demonstrate three independent neural signals.

### 17.3 D16-D2/D3 — Partial-volume-aware estimation and noise-matched recovery

D2 compared hard masks and continuous tissue/depth mixing models with holdouts. At the 20% valid-ribbon threshold, the cohort median gain of the fully depth-specific ratio model over its depth-common comparator was **−0.001645** R². Median common-model R² was 0.00643; median full-model R² was 0.00588 (a difference of medians is not the median paired difference).

D3 injected known signals into noise-matched observations and checked empirical reproducibility between spatial views. At the tested 0.5 PSC injection, superficial–deep recovery correlations ranged approximately 0.655–0.820 and middle-contrast correlations 0.740–0.837. Empirical split-view correlations were weaker:

| Participant | Superficial–deep | Middle contrast |
|---|---:|---:|
| sub-05 | 0.1992 | −0.0131 |
| sub-06 | 0.2262 | −0.1102 |
| sub-09 | 0.4809 | 0.0986 |
| sub-10 | −0.1158 | 0.0136 |

The estimator can recover sufficiently strong injected signals. That does not imply the measured recordings contain those signals with comparable magnitude, spatial structure or vascular specificity.

### 17.4 D16-D4 — Effective depth dimensionality

Models: N = nuisance-only baseline, C = depth-common mode, CS = common + superficial–deep contrast, CM = common + middle contrast, CSM = all three. LOSO selects regularization without the evaluated participant; it does not create an independent acquisition.

| Increment | Method | Median held-out R² gain | Participants positive / 4 | Lower bound above zero / 4 | Both halves positive / 4 |
|---|---|---:|---:|---:|---:|
| N → C | Fixed | +0.00413884 | 4 | 4 | 4 |
| C → CS | Fixed | −0.00077534 | 1 | 0 | 1 |
| C → CS | LOSO | +0.00014096 | 3 | 2 | 3 |
| CS → CSM | Fixed | −0.00071229 | 0 | 0 | 0 |
| CS → CSM | LOSO | −0.00000121 | 1 | 0 | 1 |
| C → CM | Fixed | −0.00071188 | 0 | 0 | 0 |
| C → CM | LOSO | −0.00000099 | 1 | 0 | 1 |
| C → CSM | Fixed | −0.00164525 | 1 | 0 | 0 |
| CM → CSM | Fixed | −0.00072097 | 1 | 0 | 1 |

The depth-common signal is the strongest measurement-supported candidate. The extra superficial–deep contrast is weak under regularization; there is no robust empirical basis here for three independent dynamical nodes per anatomical territory.

### 17.5 D16-D5/D6 — Individual cortical territories and spatial validation

D5 constructed geometrically connected individualized cortical subdivisions for K = 1, 2, 3, 4, 6, 8. All 24 subject–K combinations passed the anatomical screen with 100% retained coverage. K denotes a requested number of anatomical territories, not histologically or functionally established regions.

| Participant | Eligible EPI rows | K=8 worst perturbation Dice | K=8 mixing condition |
|---|---:|---:|---:|
| sub-05 | 3,309 | 0.8080 | 1.0794 |
| sub-06 | 2,390 | 0.8073 | 1.0799 |
| sub-09 | 3,608 | 0.7691 | 1.3353 |
| sub-10 | 2,426 | 0.7864 | 1.0941 |

D6 evaluated empirical spatial resolution with separated spatial views. K=1 was selected for the ratio signal in all four participants at both tested gaps; median gains of K=2 and K=8 relative to K=1 were −0.001211 and −0.010465. A LOSO superficial–deep increment at K=6 was +0.0004218 (4/4 positive, 2 lower bounds above zero), and at K=8 +0.0004064. These weak gains do not validate the proposed individual territories as distinct functional units.

### 17.6 D16-D7/D8 — Territory-specific depth regularization and spatial gaps

D7 regularized local depth contrasts rather than freely estimating three independent signals per territory. At K=6, median local-model gain relative to the single common model was +0.001538 (4/4 positive; 3 lower bounds above zero), and relative to the shared model +0.000307 (4/4 positive). Adding the middle contrast yielded only +0.00000837 median gain. At K=8, the local versus single-common gain was +0.001632.

D8 introduced stronger spatial separation and smooth comparators. For K=6 at 1.5 mm, local versus single-common gain was +0.001705 (4/4 positive), but local versus smooth superficial–deep gain was +0.00008134 (4/4 positive, only 1 lower bound above zero). At 2.5 mm the latter increment was +0.00014583 (4/4 positive, 2 lower bounds above zero). The K=8 comparison at the larger gap was available for only two subjects. Small improvements over a coarse baseline can reflect smooth fields rather than evidence for distinct local nodes.

### 17.7 D16-D9/D10 — Spatial field models and uncertainty

D9 selected a regularized six-territory common-plus-superficial–deep model under its LOSO procedure; it did not beat the smooth comparator in any of the eight subject-by-gap comparisons. At 1.5 mm, held-out R² was 0.009141, 0.015287, 0.011342 and 0.002360 respectively (sub-05/06/09/10).

D10 compared coarse spatial common modes and depth-specific continuous modes; the selected common model at 1.5 mm was the robust C6S0 model (regularization 1).

| Participant | Common model gain vs single | Common gain vs smooth | Additional depth gain vs selected common |
|---|---:|---:|---:|
| sub-05 | +0.002033 | −0.000845 | −0.000117 |
| sub-06 | +0.005421 | +0.002595 | −0.001052 |
| sub-09 | +0.001828 | −0.000292 | +0.000697 |
| sub-10 | +0.001245 | +0.000216 | −0.001410 |

Coarse spatial variation may be real at the measurement level. Discrete boundaries and independent depth dimensions are not established by these comparisons. The same acquisitions were reused throughout D6–D10.

### 17.8 D16-D11/D12 — Observability and stimulus-conditioned recovery

D11 used noise-matched recovery under combined uncertainty to qualify fields (0.5 PSC, τ=8 s in the tested primary scenario). No participant had a qualifying C, SD, MID or C1-global-only component under the fixed gate. Global interval widths were broad (median 1.8494, 2.0310, 1.5597, 1.8319 PSC across participants). Simulated interval coverage ranged approximately 0.900–0.947; wide coverage is not precise measurement.

D12 tested known coded input to improve the recovery of two spatially distinct depth-common fields, C0 and C1, with combined vascular uncertainty and 0.5 PSC simulated signal. Signal recovery qualified 2/4; directed recovery 0/4.

| Participant | Edge AUROC | AUROC vs common input | Edge sensitivity |
|---|---:|---:|---:|
| sub-05 | 0.728 | 0.767 | 0.273 |
| sub-06 | 0.715 | 0.728 | 0.180 |
| sub-09 | 0.726 | 0.750 | 0.387 |
| sub-10 | 0.698 | 0.717 | 0.238 |

The known input aids response estimation but does not ensure a directed edge is distinguishable from filtered shared input. These codes are known simulated inputs, not verified task timing in the empirical dataset.

### 17.9 D16-D13A/B — Direct response versus network transmission

D13A restricted the problem to directly observable responses under controlled input. At the primary 0.5 PSC combined uncertainty setting for C0/C1, C0 qualified 4/4 and C1 3/4; superficial–deep and middle-depth secondary components each qualified 0/4. The restricted two-field response experiment was thus worth challenging with a harder simulation.

D13B introduced cross-response amplitude 0.25 PSC in the presence of a 0.5 PSC local response, under ±20% local-response variation. The primary C0/C1 cross-response and serial-response gates both qualified **0/4 participants** (0/40 qualifying folds for the tested gates). Median cross-response ranking AUROC was 0.93173, but sensitivity only 0.29590; serial correct recovery was approximately 0.03320. Strong ranking is insufficient when the operating point cannot reliably distinguish serial transmission from a direct response.

**Decision:** retain independent observable responses as the candidate measurement representation. Do not assign causal or directed neural edges from these results.

### 17.10 D16-D14A — Measured-response transfer

D14A evaluates whether independently sampled spatial views of the actual recording contain reproducible depth-common fields. It is not a GBB neural-state fit or a genuine forecast: observed values of the training spatial view at test times are available. The analysis comprises 1,440 checks spanning signals, nuisance preprocessing, gaps, spatial folds, half-directions and observation-geometry variants; the primary comparison was frozen (ratio, trend+motion, ensemble, 1.5 mm). Each participant has ten spatial-fold × time-direction checks in the primary condition.

| Participant | C0 passing checks / 10 | C1 passing checks / 10 | Median C0 r | Median C1 partial r | Pooled C0 R² | Pooled C1 increment |
|---|---:|---:|---:|---:|---:|---:|
| sub-05 | 6 | 1 | 0.70358 | 0.24280 | +0.00113322 | −0.00081997 |
| sub-06 | 9 | 1 | 0.69958 | 0.38304 | +0.00858328 | −0.00413450 |
| sub-09 | 8 | 3 | 0.77721 | 0.32857 | +0.00344736 | +0.00011516 |
| sub-10 | 4 | 1 | 0.45518 | 0.28620 | −0.00080824 | −0.00036017 |

The cohort median pooled C0 R² was **0.00229029** (0.229% of the specified projected target energy); median incremental C1 gain was **−0.00059007** (−0.059 percentage points). Moderate temporal correlations coexist with poor energy-normalized transfer. First-difference C0 correlations were 0.75236, 0.65826, 0.65078 and 0.56484; these descriptive results suggest shared temporal structure, not a neural source.

The original participant gate qualified C0 for only 2/4 and C1 for 0/4. Sensitivity settings (ratio with intercept, 1.5 mm: 3/4 C0, median pooled R² 0.009019; ratio trend+motion, 2.5 mm: 2/4, 0.002261; bright/BOLD trend+motion, 1.5 mm: 3/4, 0.009794) did not authorize changing the primary condition. No tested configuration qualified C1 at the participant-level gate. The recorded decision was defer_dynamical_fit.

### 17.11 D16-D14B — Response calibration and tissue-specificity audit

Implemented diagnostic branch; no completed cohort results verified as of this update.

The frozen primary analysis remains unchanged. The new audit reproduces D14A baseline scores, estimates a bounded scalar gain on the calibration half (not the test half), and compares transferred calibration with a test-fitted diagnostic ceiling. It also examines field versus total projected energy, centered and first-difference diagnostics, and geometry-selected reference tissue time series (CSF, white matter and non-S1 grey matter). Reference selection is anatomical rather than activation-based; availability and purity are recorded.

The design includes 480 checks across four participants, five folds, two time directions, two gaps, two nuisance models and three signals. The 12 synthetic software tests do not establish an empirical result. No automatic advancement to C1, depth-specific or directed models is permitted.

A positive tissue-specific, transferable calibrated C0 result would motivate a separately frozen independent-run replication. A poor test-fitted ceiling suggests attenuation alone is insufficient; nonspecific tissue effects or nonstationary calibration would require investigation. Regardless of outcome, repeated use of these recordings makes the analyses exploratory.

### 17.12 Result lineage

The current update reconciles the original validation document with available run summaries and review archives. Representative records:

| Evidence | Source artifact |
|---|---|
| D14 noiseless-CBV positive | D14_noiseless_CBV_seeds01_05_results.zip (five summaries, seed 1 reference, RunPod numerical arrays, logs and completion manifests); seed 1 log |
| D14 latent substitution controls | D14_substitution_controls_results.zip (15 per-seed summaries and numerical arrays, control ground truths, launch records and aggregate CSV) |
| D15 functional/registration/pilot | Sub-07 pilot and two-run audits, D15-IIf participant/summary reports, Jülich-only review |
| D15 recovery limits | D15IIk_results.zip, D15IIk_B_results.zip, D15IIk_C_results.zip, D15IIk_C2_results.zip, D15IIk_E_results(1).zip, D15IIk_F_results.zip |
| D16 geometry and depth | D16-A/B/C and D0/D1/D2 reviews; D3–D8 result archives |
| D16 spatial and response testing | D16_D9_results.zip through D16_D12_results.zip, D16_D13_results.zip, D16_D13B_results.zip, D16_D14A_results.zip |
| D16 next diagnostic | GBB_D16_D14B.zip implementation and README |

The tables report selected primary comparisons and explicitly labeled sensitivity experiments. Full per-fold and per-replicate values, candidate failures, QC, protocols and provenance remain in the experiment artifacts. The result archive filenames are provenance references, not presumed repository-relative links.


## 18. What the evidence supports — and where it stops

| Supported under the stated conditions | Not established |
|---|---|
| Recoverable effective persistence ordering with constrained gates/context, including interventions and reversal. | A membrane or synaptic time constant; unconditional absolute calibration. |
| Recoverable signed intrinsic drive in the protected architecture; quantitative matched recovery robust to tested noise. | Cellular excitation/inhibition balance, neurotransmitter identity, or absolute drive scale in every architecture. |
| Matched signed linear and realized nonlinear function recovery, including null controls. | Anatomical connectivity, biological causality or unrestricted FastKAN parameter uniqueness. |
| Joint mechanism recovery in all five latent and all five noiseless-CBV initializations; near-zero or near-constant substituted parameters in 15 latent control fits. | Generalization to different generated networks or observation models, formal control-gate acceptance, CBV substitution-control recovery, or global structural identifiability. |
| Automated native-space S1 candidate ribbons, three geometrical depth bands and numerical tissue fractions. | Exact histological boundaries, independent validation of cortical depth, or three independent neural signals. |
| Some constrained models recover injected fields, and a depth-common measurement signal is detectable in parts of the cohort. | Reliable functional digit nodes, robust C1/depth contrast, precise neural timescales or empirical directed edges. |

The appropriate real-data language remains **effective, biologically interpretable dynamical quantities and mechanistic hypotheses**, conditional on stability, falsification, measurement specificity and independent validation. A parameter name does not impart mechanistic meaning.


## 19. Next validation level: structural mismatch

With the matched D14 positive confirmation complete and the latent substitution-control results available, the next targeted falsification step is to repeat the controls through noiseless CBV. The broader next validation level is not to make the matched generator indefinitely more elaborate.

The next validation level should deliberately break the generator/model equivalence.

### 19.1 Independent nonlinear state-space generator

Generate trajectories from a nonlinear system that does not share the exact GBB equations.

Exact parameter equality may no longer be meaningful.

Evaluation should instead focus on system-level quantities such as:

- persistence / relaxation;
- local Jacobian structure;
- perturbation-response relationships;
- direction and sign of influence where identifiable;
- response propagation.

### 19.2 Biophysical neural-mass generator

A further level should use a structurally different neural-mass model, for example Wilson-Cowan-type dynamics followed by a CBV observation model.

The question becomes:

> do GBB outputs correspond to independently defined dynamical properties when the true system is not a CfC + anchored-RBF model?

This is much closer to the real neuroscience use case.

<a id="roadmap"></a>

## 20. Current decision and next validation steps

The original real-data feasibility pilot has been superseded by D15 and D16. The project is now at the **observation-model and empirical observability stage**, in parallel with matched joint-mechanism recovery. It is not yet at the stage of validated subject-native GBB neural parameter mapping.

| Priority | Next experiment | Advancement condition |
|---|---|---|
| 1 — Synthetic | **Completed:** D14 CBV seeds 2–5 confirmation (5/5 positive fits in total). | All predefined recovery criteria and parity checks passed; all five fits stopped at the Adam step ceiling, not the convergence criterion. |
| 2 — Synthetic | Extend the completed latent network-null, drive-null and flat-τ controls to noiseless CBV, initially one seed each, then five if warranted. | Freeze null-specific absolute-error and leakage criteria and verify that the remaining true mechanisms are recovered; report all runs and distinguish completion from scientific acceptance. |
| 3 — Empirical | Run D16-D14B fixed calibration/tissue-specificity diagnostic. | Assess transferable C0 gain versus baseline, references and diagnostic ceiling; report missing reference classes. No post-hoc primary selection. |
| 4 — Empirical | Freeze a single-component measurement representation and reproduce on independent acquisition(s), if D14B warrants it. | Repeat across independent runs with predefined QC, timing, spatial separation and baseline comparisons. A failure leads to further acquisition/timing audit, not model expansion. |
| 5 — Synthetic | Challenge the full mechanistic model with structurally different dynamics, realistic nuisance, partial volumes, uncertain haemodynamics and sampling. | Recover defined system-level quantities and report uncertainty, sensitivity, false positives and abstention, including common-input alternatives. |
| 6 — Empirical | Evaluate a restricted one-component forecast only after measurement validation; expand dimensions conditionally. | Held-out forecast gains against simple baselines, stability across seeds and independent acquisition, and recovery under the observation uncertainty. |
| 7 — Generalization | Introduce a separate open 7T-CBV sensorimotor dataset with S1 and M1 coverage. | Frozen pipeline transfers; dataset-specific acquisition configuration is documented; independent replication, not tuning the present cohort. |
| 8 — Biological | Test independently defined biological predictions and cross-subject correspondence. | Independent evidence supports the direction, spatial distribution and interpretation of effective quantities. |

The relevant practical model size is determined by the number of demonstrably measurable components, not by the number of anatomical parcels that can be drawn. Three depth bands may still be useful as an observation geometry even when only one depth-common signal is defensible. Simulating improved acquisitions and including additional datasets are logical future steps; neither is evidence of present-day empirical recovery.


## 21. Cross-subject functional-laminar correspondence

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

## 22. Face validity versus biological validation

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

## 23. Summary

The validation programme has moved beyond a purely predictive prototype. Controlled synthetic experiments demonstrate mechanism-specific recovery, intervention and null/reversal testing, and repeatable joint latent recovery. All five noiseless-CBV positive fits pass the unchanged joint acceptance criteria, extending this result through a known observation transform. Fifteen latent substitution-control fits provide further evidence that absent or constant mechanisms are not replaced by substantial spurious effects in the matched latent setting. CBV substitution controls, realistic observation uncertainty, structural mismatch and biological validation remain open.

The empirical results are equally informative: highly reproducible anatomical processing and a numerically well-conditioned mixing matrix do not guarantee functionally distinct nodes or independently observable depth dynamics. D15–D16 now explicitly constrain which measurement-level components may be considered for future GBB training. D16-D14A did not meet its advancement gate; D16-D14B is the next diagnostic experiment, not evidence of a successful forecast.

Interpretability must be demonstrated through recovery, intervention, falsification, stability, and independent validation rather than assumed from parameter naming or architectural transparency.
