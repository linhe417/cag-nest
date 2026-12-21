# Additional CPU experiments

alpha = 0.1 throughout. Gains are in accuracy points. "Harm" is the fraction
of test domains on which a deployed update has gain <= 0. All numbers come
from the cached predictions in this folder.

## 1. Further label-free baselines (`label_free_baselines.py`, 100 splits)

Harm (%) / gain.

| Setting | CAG conformal | Dis2 (conformal) | Risk monitor (conformal) | Learned selector (conformal) | Oracle |
|---|---|---|---|---|---|
| CIFAR-10-C seen | 5.9 / 4.97 | 9.7 / 2.20 | 7.8 / 2.64 | 6.8 / 6.26 | 0 / 7.13 |
| CIFAR-10-C held-out corruption | 6.2 / 4.82 | 9.3 / 1.25 | 8.3 / 2.24 | 8.2 / 5.97 | 0 / 6.89 |
| Digits TTA seen | 5.7 / 6.30 | 7.8 / 6.49 | 9.3 / 3.53 | 8.4 / 6.40 | 0 / 8.14 |
| Digits TTA held-out family | 8.6 / 6.18 | 10.5 / 6.45 | 10.9 / 3.05 | 8.4 / 6.56 | 0 / 8.19 |
| Digits replace seen | 8.4 / 5.48 | 7.0 / 3.02 | 4.1 / 3.36 | 8.6 / 5.79 | 0 / 8.73 |
| Digits replace held-out family | **11.8** / 5.24 | 9.0 / 2.69 | 6.0 / 2.60 | 11.2 / 5.20 | 0 / 8.60 |

The plug-in versions of both baselines exceed alpha in most settings (risk
monitor 12-17 %, Dis2 up to 27 %). CAG conformal exceeds alpha in the Digits
replace held-out protocol.

## 2. CAG-blend against tuned learned selectors (`head_to_head.py`, 50 repetitions)

Identical splits. Six regressors; `learned_cv` picks one by grouped
cross-validation on the reference domains; `learned_best` picks the best one
on the test domains after the fact. Differences are paired, with standard
errors. Harm (%) / gain.

| Setting | CAG-blend K=16 | learned rf | learned_cv | learned_best | gain diff, cv - blend | harm diff, cv - blend |
|---|---|---|---|---|---|---|
| CIFAR seen N=20 | 3.0 / 3.69 | 8.2 / 3.25 | 9.6 / 4.59 | 4.9 / 4.81 | +0.89 ± 0.32 | +6.6 ± 1.3 |
| CIFAR seen N=64 | 4.8 / 5.74 | 7.6 / 5.26 | 8.0 / 5.66 | 6.0 / 5.79 | -0.08 ± 0.08 | +3.2 ± 0.6 |
| CIFAR seen N=160 | 6.4 / 6.19 | 10.4 / 5.94 | 10.0 / 5.95 | 8.5 / 6.11 | -0.24 ± 0.04 | +3.6 ± 0.5 |
| CIFAR held-out | 6.6 / 6.12 | 9.9 / 5.97 | 9.6 / 5.98 | 7.5 / 6.28 | -0.14 ± 0.07 | +3.0 ± 0.8 |
| Digits TTA seen N=20 | 5.2 / 4.04 | 7.6 / 4.00 | 6.6 / 4.14 | 5.7 / 4.79 | +0.09 ± 0.31 | +1.4 ± 1.0 |
| Digits TTA seen N=64 | 6.4 / 5.53 | 8.6 / 5.75 | 8.5 / 5.77 | 7.7 / 6.03 | +0.24 ± 0.18 | +2.1 ± 0.7 |
| Digits TTA seen N=160 | 6.0 / 6.46 | 9.6 / 6.48 | 10.4 / 6.52 | 8.7 / 6.62 | +0.06 ± 0.06 | +4.4 ± 0.6 |
| Digits TTA held-out | 9.1 / 6.32 | 12.4 / 6.49 | 12.1 / 6.42 | 7.1 / 6.83 | +0.10 ± 0.09 | +3.0 ± 1.0 |
| Digits replace seen N=20 | 5.9 / 2.96 | 8.3 / 2.50 | 9.4 / 2.79 | 5.9 / 3.06 | -0.17 ± 0.31 | +3.5 ± 1.3 |
| Digits replace seen N=64 | 5.5 / 4.80 | 9.3 / 4.88 | 8.9 / 4.77 | 7.8 / 4.91 | -0.03 ± 0.16 | +3.4 ± 0.8 |
| Digits replace seen N=160 | 6.1 / 5.72 | 10.0 / 5.94 | 9.8 / 5.85 | 8.7 / 5.88 | +0.14 ± 0.07 | +3.6 ± 0.4 |
| Digits replace held-out | 7.9 / 5.34 | 13.7 / 5.70 | 14.1 / 5.63 | 9.1 / 5.99 | +0.28 ± 0.15 | +6.2 ± 1.1 |

Held-out protocols, number of groups whose harm exceeds alpha:
CIFAR blend 3/15, learned_cv 6/15; Digits TTA blend 5/16, learned_cv 6/16;
Digits replace blend 3/16, learned_cv 9/16.

Blend constant K in {8, 16, 32, 64}: gains differ by at most 0.2 points for
N >= 64; larger K lowers harm slightly. With N = 20 stratified CAG and K = 64
are better on Digits TTA.

## 3. Non-exchangeable calibration and test domains (`stress.py`, 5 splits)

Harm (%) / gain.

| Scenario | CAG conformal | CAG-blend K=16 | Learned (conformal) | ATC (conformal) | Always | Oracle |
|---|---|---|---|---|---|---|
| CIFAR severity low -> high | 6.3 / 8.38 | 8.3 / 11.40 | 8.2 / 10.39 | 33.7 / -3.51 | 38.3 / 6.96 | 12.46 |
| CIFAR severity high -> low | 4.7 / 0.57 | 0.8 / 1.81 | 2.5 / 1.54 | 2.7 / -0.52 | 76.7 / -9.32 | 2.21 |
| CIFAR prior uniform -> skewed | **40.5** / -3.23 | **51.9** / -5.03 | **77.1** / -11.58 | 7.1 / -0.31 | 78.0 / -10.98 | 4.34 |
| CIFAR prior skewed -> uniform | 0.0 / 5.77 | 5.6 / 7.82 | 2.4 / 4.69 | 10.0 / -1.14 | 44.7 / 4.81 | 9.44 |
| CIFAR batch 128 -> 16 | 0.0 / 0.62 | 1.6 / 5.08 | 8.1 / 2.83 | 48.4 / -14.84 | 69.3 / -5.99 | 5.90 |
| CIFAR batch 16 -> 128 | **20.0** / 3.89 | 3.5 / 7.17 | **13.5** / 5.75 | 0.0 / 1.01 | 52.7 / 0.08 | 7.89 |
| Digits TTA one family -> two | **20.9** / 7.17 | 6.3 / 6.51 | **15.8** / 6.64 | 21.6 / 2.73 | 26.4 / 7.19 | 9.03 |
| Digits TTA photometric -> geometric | **22.5** / 5.24 | **20.1** / 5.49 | **27.1** / 3.65 | 31.7 / 1.97 | 33.5 / 5.81 | 7.57 |
| Digits TTA geometric -> photometric | 1.9 / 6.74 | 9.1 / 7.09 | 3.5 / 5.38 | 2.1 / 4.34 | 16.6 / 7.67 | 8.84 |
| Digits TTA batch >= 64 -> <= 16 | 4.6 / 7.02 | **22.0** / 6.39 | **22.7** / 6.72 | 25.4 / 3.70 | 34.0 / 5.90 | 9.92 |
| Digits replace one family -> two | **18.3** / 5.58 | **12.8** / 5.90 | **16.3** / 5.98 | 19.3 / 3.58 | 27.6 / 5.96 | 9.13 |
| Digits replace photometric -> geometric | **28.1** / 5.10 | **19.9** / 4.35 | **27.7** / 3.05 | 25.2 / 2.77 | 35.1 / 5.55 | 7.48 |
| Digits replace geometric -> photometric | 2.2 / 4.67 | 2.8 / 5.66 | 1.7 / 5.15 | 1.0 / 4.28 | 18.7 / 6.95 | 9.74 |
| Digits replace batch >= 64 -> <= 16 | 4.4 / 5.85 | 5.6 / 5.98 | 11.4 / 6.10 | 4.7 / 3.07 | 25.3 / 6.79 | 9.63 |

No method keeps harm below alpha in every scenario. A change of class prior
between calibration and test domains is the worst case for every method that
uses the reference law (CAG, CAG-blend, learned selector).

## 4. Stratification and batch size (`stress.py`, 100 splits, CAG conformal)

| Strata | CIFAR | Digits TTA | Digits replace |
|---|---|---|---|
| conf0 | 6.5 / 6.10 | 7.5 / 5.46 | 7.3 / 4.36 |
| consensus | 7.5 / 3.84 | 5.6 / 6.45 | 8.6 / 5.44 |
| consensus x collapse | 8.7 / 3.23 | 6.3 / 6.28 | 9.3 / 5.46 |
| consensus x conf0 | 6.5 / 5.03 | 6.4 / 6.41 | 8.8 / 5.42 |

With consensus strata on CIFAR, harm is 0.4 % for b = 16 and 14.9 % for
b = 128: validity holds on average over domains, not within each batch size.

## 5. Is Gamma* informative? (`stress.py`)

AUROC for separating helpful from harmful (domain, update) pairs:

| | Gamma* | confidence diff. | ATC diff. | learned prediction |
|---|---|---|---|---|
| CIFAR | 0.90 | 0.80 | 0.80 | 0.97 |
| Digits TTA | 0.69 | 0.55 | 0.57 | 0.78 |
| Digits replace | 0.76 | 0.59 | 0.61 | 0.83 |

Digits TTA, harmful rate by Gamma*: not certified 45 %, (0, 1] 30 %,
(1, 1.5] 11 %, (1.5, 2] 2.5 %, > 2 0 %.

## 6. Run time (`runtime.py`, one CPU thread, 1000 images, 4 updates)

| Step | ms |
|---|---|
| CAG decision at fixed Gamma | 0.45 |
| CAG decision with robustness values | 0.55 |
| CAG-blend decision (30-point grid) | 41.6 |
| Learned selector decision | 10.9 |
| Dis2 / risk monitor scores | 0.16 |
| One ResNet-20 forward pass | 1486 |
| Offline: reference counts, 100 domains | 76 |
| Offline: fit CAG-model, 100 domains | 12770 |

Every decision rule costs well under 1 % of one forward pass. A method that
needs M stochastic forward passes per model costs about M x 1.5 s per
candidate on this machine.

## 7. Select-then-certify (`select_certify.py`, 20 repetitions)

A CV-tuned learned selector proposes one update; it is deployed only if the
CAG lower bound of that update is positive at the calibrated Gamma.
Harm (%) / gain.

| Setting | CAG-blend | learned_cv | STC strata | STC blend | learned AND blend | Oracle |
|---|---|---|---|---|---|---|
| CIFAR seen N=20 | 5.2 / 4.13 | 8.1 / 4.46 | 1.8 / 2.25 | 4.1 / 3.64 | 1.3 / 1.59 | 6.90 |
| CIFAR seen N=64 | 4.3 / 5.78 | 6.8 / 5.73 | 2.8 / 1.94 | 4.3 / 5.51 | 1.8 / 3.19 | 6.85 |
| CIFAR seen N=160 | 7.0 / 6.01 | 10.4 / 5.78 | 0.6 / 2.15 | 5.8 / 5.89 | 4.4 / 3.93 | 6.81 |
| CIFAR held-out | 6.6 / 6.12 | 9.6 / 5.98 | 0.4 / 2.13 | 6.8 / 6.02 | 4.4 / 3.95 | 6.89 |
| Digits TTA seen N=20 | 6.6 / 4.36 | 6.8 / 4.35 | 4.8 / 5.01 | 6.6 / 4.83 | 0.7 / 1.04 | 8.30 |
| Digits TTA seen N=64 | 7.7 / 5.84 | 8.0 / 5.83 | 6.0 / 5.89 | 8.3 / 6.06 | 1.1 / 1.56 | 8.22 |
| Digits TTA seen N=160 | 5.6 / 6.51 | 10.6 / 6.64 | 4.4 / 6.00 | 7.3 / 6.55 | 1.3 / 2.10 | 8.43 |
| Digits TTA held-out | 9.1 / 6.32 | 12.1 / 6.42 | 4.6 / 5.83 | 8.5 / 6.46 | 2.5 / 2.54 | 8.22 |
| Digits replace seen N=20 | 6.6 / 3.25 | 8.8 / 2.64 | 4.6 / 2.30 | 4.8 / 2.78 | 1.7 / 1.71 | 8.71 |
| Digits replace seen N=64 | 6.1 / 5.01 | 9.0 / 4.87 | 3.6 / 3.20 | 5.8 / 4.96 | 2.1 / 3.87 | 8.62 |
| Digits replace seen N=160 | 6.6 / 5.91 | 10.0 / 5.95 | 2.8 / 2.87 | 6.2 / 5.82 | 3.4 / 4.88 | 8.83 |
| Digits replace held-out | 7.9 / 5.34 | 14.1 / 5.63 | 1.9 / 1.50 | 7.4 / 5.28 | 4.3 / 4.59 | 8.62 |

STC blend is within 0.5 points of CAG-blend everywhere (paired differences
-0.49 to +0.46) and is not an improvement. STC strata is the safest rule
(held-out groups over alpha: 0/15, 3/16, 1/16) but loses 2-4 points on CIFAR
and on the replacement menu.

## 8. Menu-size-invariant strata and shrinkage (`strata_calib.py`, part A, 15 repetitions)

Strata given by the fraction of other updates that agree (3 bins) crossed
with conf_a > 0.9 give the same gain as consensus strata (within 0.4 points
on the seen protocols; +0.84 on CIFAR held-out, -0.60 on Digits TTA held-out).
Crossing with f0 confidence instead lowers the gain of the plug-in rule.
Empirical-Bayes shrinkage towards the stratum law pooled over updates changes
gains by at most 0.1 points. Inside CAG-blend the new strata with shrinkage
lower the gain by up to 0.8 points at N = 20 and change it by at most 0.2
points otherwise.
The fraction-based strata keep the number of strata fixed as the menu grows,
which can only be tested on a larger menu.

## 9. Group-conditional and weighted calibration (`strata_calib.py`, part B)

- Calibration with no domains of the test type cannot be rescued by any
  re-calibration: CIFAR prior uniform -> skewed stays at 51-78 % harm for
  CAG-blend except with the narrow kernel (12.5 %, negative gain).
- Adding 15 % of the test type to the calibration domains is what helps:
  CAG-blend harm on CIFAR prior uniform -> skewed falls from 52.7 % to 6.6 %
  with ordinary marginal calibration.
- Mondrian calibration by batch size never deploys on a batch size that is
  absent from calibration (0 % harm, 0 gain), which is the desired
  behaviour; with N >= 64 it lowers the worst-group harm of CAG-blend on
  CIFAR seen (7.0 -> 2.9 % at N = 64, 7.9 -> 5.4 % at N = 160) for a loss of
  0.0-0.6 points. With N = 20 the groups are too small and it never deploys.
- Mondrian calibration by the entropy of the f0 prediction marginal lowers
  harm on CIFAR held-out (7.5 -> 3.2 %, gain 6.12 -> 6.27) but is harmful
  under prior shift (78 %).
- Kernel-weighted calibration is safe but loses most of the gain at h = 1 and
  is close to marginal calibration at h = 2.

## 10. Support-aware deployment (`support_check.py`, 12 repetitions, 5 splits per shift)

A test domain is flagged when its distance to the nearest calibration domain
(standardised label-free domain features) exceeds the (1 - beta) quantile of
leave-one-out nearest-neighbour distances among calibration domains. Flagged
domains keep f0 ("abstain") or use the stratified CAG decision ("fallback").
Harm (%) / gain.

| Setting | CAG-blend | blend, abstain 0.05 | blend, fallback 0.1 | blend, fallback 0.2 | learned | learned, abstain 0.1 | flagged (beta 0.05/0.1/0.2) |
|---|---|---|---|---|---|---|---|
| CIFAR seen N=160 | 7.3 / 5.89 | 7.3 / 5.37 | 7.1 / 5.25 | 6.5 / 4.77 | 11.3 / 5.57 | 11.0 / 4.64 | 4 / 8 / 20 % |
| Digits TTA seen N=160 | 5.0 / 6.57 | 4.5 / 5.67 | 4.8 / 6.41 | 4.6 / 6.26 | 9.0 / 6.63 | 7.6 / 4.28 | 4 / 11 / 22 % |
| Digits replace seen N=160 | 6.8 / 6.08 | 6.4 / 5.26 | 6.2 / 5.11 | 5.6 / 4.53 | 11.1 / 6.27 | 9.5 / 4.56 | 5 / 10 / 21 % |
| CIFAR held-out | 7.5 / 6.12 | 7.3 / 4.93 | 7.3 / 4.56 | 6.3 / 3.72 | 9.7 / 6.03 | 9.3 / 4.31 | 7 / 12 / 24 % |
| CIFAR prior uniform -> skewed | 52.7 / -5.04 | 17.5 / 1.59 | 6.3 / 2.10 | 1.9 / 2.34 | 78.0 / -11.54 | 6.0 / 0.34 | 57 / 89 / 99 % |
| CIFAR batch 16 -> 128 | 11.6 / 6.72 | 0.0 / 0.00 | 21.2 / 3.00 | 21.2 / 3.00 | 24.8 / 4.39 | 0.0 / 0.00 | 100 % |
| Digits TTA batch >= 64 -> <= 16 | 17.8 / 6.75 | 0.0 / 0.00 | 4.3 / 6.35 | 4.3 / 6.35 | 26.2 / 6.97 | 0.0 / 0.00 | 100 % |
| Digits TTA photometric -> geometric | 15.9 / 5.68 | 13.2 / 3.13 | 13.1 / 5.55 | 11.5 / 5.40 | 30.2 / 5.24 | 19.2 / 1.89 | 13 / 27 / 46 % |
| Digits replace photometric -> geometric | 18.2 / 4.14 | 12.3 / 2.22 | 13.1 / 2.35 | 11.7 / 2.15 | 35.9 / 2.75 | 20.5 / 0.48 | 23 / 40 / 61 % |

- Shifts in batch size and class prior are detected almost always, and
  abstention turns the worst failures of every rule into safe non-deployment.
- Fallback to stratified CAG keeps part of the gain under the prior shift
  (1.9 % harm, 2.34 points at beta = 0.2) but inherits the failure of the
  stratified rule under the CIFAR batch shift (21.2 %).
- Shifts between corruption families are detected only partly (13-61 %), and
  harm stays above alpha.
- In-distribution, flagged domains are disproportionately the high-gain ones,
  so the cost is larger than the flag rate suggests: for CAG-blend with
  fallback at beta = 0.1 it is 0.2-1.0 points in the seen protocols and
  0.1-2.0 points in the held-out protocols, and more with abstention.
- In the held-out protocols fallback at beta = 0.2 reduces the groups over
  alpha for CAG-blend from 4/15, 3/16, 4/16 to 2/15, 3/16, 1/16.

## 11. Domain-adaptive reference laws (`local_reference.py`, 8 repetitions, 5 splits per shift)

Harm (%) / gain. "Pooled" is the usual stratified law; kNN uses the k nearest
reference domains in label-free features, shrunk towards the pooled law
(kappa = 20); "label shift" reweights reference flip points by the class
prior estimated with BBSE.

| Setting | strata, pooled | strata, kNN10 | strata, kNN25 | strata, label shift | CAG-blend | blend, kNN10 | learned (sec. 10) |
|---|---|---|---|---|---|---|---|
| CIFAR seen N=64 | 0.8 / 2.28 | 3.1 / 4.80 | 2.5 / 4.15 | 3.1 / 1.07 | 4.1 / 5.63 | 4.6 / 5.82 | 7.4 / 4.50 |
| CIFAR seen N=160 | 1.0 / 2.60 | 5.6 / 5.45 | 3.8 / 5.01 | 3.5 / 0.95 | 8.1 / 5.95 | 8.7 / 5.89 | 11.3 / 5.57 |
| CIFAR held-out | 0.3 / 1.86 | 4.7 / 5.99 | 2.8 / 5.66 | 3.0 / 1.01 | 7.5 / 6.12 | 7.7 / 6.12 | 9.7 / 6.03 |
| Digits TTA seen N=160 | 3.3 / 6.13 | 5.2 / 6.06 | 5.1 / 6.45 | 7.5 / 3.23 | 4.9 / 6.59 | 4.4 / 6.55 | 9.0 / 6.63 |
| Digits replace seen N=160 | 0.8 / 2.12 | 5.4 / 4.24 | 5.7 / 4.06 | 5.7 / 1.39 | 5.9 / 6.12 | 5.3 / 5.97 | 11.1 / 6.27 |
| Digits replace held-out | 1.4 / 1.24 | 8.9 / 4.16 | 10.5 / 4.01 | 5.3 / 0.93 | 7.6 / 5.28 | 7.7 / 5.37 | 14.2 / 5.58 |
| CIFAR prior uniform -> skewed | 1.5 / 2.26 | 45.9 / -4.78 | 41.6 / -3.90 | 12.7 / -0.93 | 52.7 / -5.04 | 49.2 / -4.60 | 78.0 / -11.54 |

- A local reference law roughly doubles the gain of stratified CAG on CIFAR
  (2.60 -> 5.45 at N = 160; 1.86 -> 5.99 held-out) and on the replacement
  menu (2.12 -> 4.24), at harm rates below alpha except Digits replace
  held-out (8.9-10.5 %, at the limit). Stratified CAG with a kNN law comes
  within 0.1-0.5 points of CAG-blend on CIFAR without a learned point model.
- Inside CAG-blend the adaptive laws change nothing (the point model dominates).
- Label-shift reweighting lowers the gain everywhere and does not repair the
  prior shift.
- Under shifts absent from calibration the kNN law is less safe than the
  pooled law (CIFAR prior shift 41-46 % against 1.5 %); it should be combined
  with the support check of section 10.

## 12. Richer support features (`support_rich.py`, 8 repetitions, 5 splits per shift)

Harm (%) / gain. "basic" is the support check of section 10; "rich" adds
per-class prediction shares and batch-level agreement features.

| Setting | CAG-blend | abstain basic | abstain rich | fallback basic | fallback rich |
|---|---|---|---|---|---|
| CIFAR seen N=160 | 8.1 / 5.95 | 7.7 / 4.99 | 7.6 / 5.05 | 7.9 / 5.91 | 8.0 / 5.95 |
| CIFAR prior uniform -> skewed | 52.7 / -5.04 | 4.9 / 0.54 | 6.8 / 1.45 | 46.8 / -4.92 | 46.0 / -4.84 |
| Digits TTA photometric -> geometric | 15.9 / 5.68 | 10.6 / 2.03 | 8.5 / 1.96 | 19.2 / 4.99 | 22.5 / 4.82 |
| Digits replace one family -> two | 12.3 / 5.92 | 6.5 / 2.55 | 5.5 / 2.00 | 12.5 / 5.44 | 13.3 / 5.08 |

- Richer features change the abstention rate by a few points either way; they
  do not close the family-shift gap. Not pursued.

## 13. Cross-fitted calibration (`cross_fit.py`, `cf_compare.py`, 10 repetitions)

5-fold cross-fitting: every labelled domain contributes an out-of-fold
calibration score, and the test decision uses the fit on all N domains.
`cf_compare.py` gives the learned selector the same folds and the same CV
choice of regressor.

| Setting | blend, split | blend, CF | learned, split | learned, CF | d gain (CF blend - CF learned) | d harm |
|---|---|---|---|---|---|---|
| CIFAR N=20 | 4.7 / 4.81 | 1.8 / 5.03 | 8.3 / 4.82 | 6.6 / 5.18 | -0.15 +- 0.39 | -4.8 |
| CIFAR N=64 | 5.0 / 5.69 | 3.5 / 5.94 | 7.2 / 5.75 | 8.6 / 5.72 | +0.23 +- 0.06 | -5.1 |
| CIFAR N=160 | 7.7 / 5.94 | 7.3 / 6.01 | 10.7 / 5.63 | 11.8 / 5.75 | +0.26 +- 0.08 | -4.5 |
| Digits TTA N=20 | 6.6 / 3.96 | 3.8 / 4.88 | 6.7 / 4.29 | 7.8 / 5.09 | -0.21 +- 0.55 | -3.9 |
| Digits TTA N=64 | 9.7 / 6.26 | 5.5 / 6.10 | 9.6 / 5.89 | 9.7 / 6.38 | -0.28 +- 0.19 | -4.2 |
| Digits TTA N=160 | 5.1 / 6.57 | 3.4 / 6.87 | 8.8 / 6.69 | 9.3 / 7.00 | -0.14 +- 0.14 | -5.9 |
| Digits replace N=20 | 9.8 / 3.79 | 7.2 / 4.28 | 13.2 / 3.12 | 9.4 / 3.72 | +0.56 +- 0.80 | -2.2 |
| Digits replace N=64 | 5.7 / 4.77 | 4.7 / 5.19 | 9.4 / 4.74 | 7.5 / 5.31 | -0.11 +- 0.15 | -2.8 |
| Digits replace N=160 | 5.9 / 6.02 | 4.5 / 6.31 | 9.5 / 6.02 | 9.6 / 6.44 | -0.13 +- 0.06 | -5.1 |

- Cross-fitting raises the gain of CAG-blend in 8 of 9 settings (up to +0.92)
  and lowers its harm rate in all 9. It also helps the learned selector.
- At the same alpha, cross-fitted CAG-blend and the cross-fitted learned
  selector are within 0.3 points of gain; CAG-blend's harm rate is 2-6 points
  lower in all 9 settings. Cross-fitted stratified CAG loses gain at small N.

## 14. Matched-harm comparison (`alpha_curve.py`, 8 repetitions, alpha in {0.03, 0.05, 0.1, 0.15, 0.2})

Both rules cross-fitted. Harm (%) / gain at each alpha.

| Setting | rule | 0.03 | 0.05 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|---|
| CIFAR N=64 | CAG-blend | 0.4 / 4.38 | 1.6 / 5.77 | 3.8 / 5.90 | 6.9 / 5.87 | 9.8 / 5.85 |
| | learned | 0.7 / 3.99 | 5.3 / 5.53 | 9.4 / 5.65 | 13.9 / 5.44 | 19.9 / 5.11 |
| CIFAR N=160 | CAG-blend | 0.9 / 5.73 | 2.3 / 6.14 | 7.4 / 6.02 | 10.6 / 5.89 | 15.4 / 5.57 |
| | learned | 1.8 / 5.35 | 4.7 / 6.03 | 11.2 / 5.83 | 15.7 / 5.63 | 20.3 / 5.35 |
| Digits TTA N=64 | CAG-blend | 0.9 / 3.61 | 1.7 / 4.87 | 5.0 / 6.00 | 8.7 / 6.48 | 15.6 / 6.79 |
| | learned | 1.8 / 4.45 | 5.6 / 5.67 | 9.6 / 6.21 | 13.5 / 6.40 | 18.7 / 6.60 |
| Digits TTA N=160 | CAG-blend | 1.2 / 5.64 | 2.5 / 6.38 | 3.6 / 6.96 | 8.3 / 7.37 | 13.1 / 7.48 |
| | learned | 2.0 / 6.27 | 5.1 / 6.78 | 8.6 / 7.08 | 14.3 / 7.18 | 18.9 / 7.25 |
| Digits replace N=64 | CAG-blend | 0.8 / 3.71 | 2.0 / 4.67 | 5.1 / 5.28 | 7.6 / 5.83 | 13.7 / 6.24 |
| | learned | 1.3 / 2.80 | 4.0 / 4.46 | 8.2 / 5.42 | 12.8 / 5.80 | 21.2 / 5.98 |
| Digits replace N=160 | CAG-blend | 0.9 / 5.22 | 1.7 / 5.51 | 4.3 / 6.35 | 6.7 / 6.53 | 14.7 / 7.14 |
| | learned | 1.7 / 5.01 | 4.4 / 5.78 | 9.8 / 6.45 | 16.1 / 6.79 | 20.1 / 6.85 |

- The learned selector realises a harm rate close to alpha; CAG-blend realises
  36-74 % of it at alpha = 0.1, so equal alpha is not equal risk.
- Read at matched realised harm, CAG-blend has the higher gain in all six
  settings (e.g. 3.8 % / 5.90 against 9.4 % / 5.65 on CIFAR N = 64; 4.3 % / 6.35
  against 4.4 % / 5.78 on Digits replace N = 160; 8.3 % / 7.37 against
  8.6 % / 7.08 on Digits TTA N = 160). Its largest gain over the sweep is also
  higher in all six settings. The learned selector's gain falls on CIFAR as
  alpha grows.
- "Fixed choice" (choose the update once at Gamma = 1, then certify it, so the
  conformal score is exact) differed from CAG-blend by at most 0.1 in a
  three-split pilot; it is not reported separately.

## 15. Richer point features (`rich_point.py`, 8 repetitions; `combo.py`, 6 repetitions)

v2 adds to the point model: the identity of the update, for every other
update whether it agrees with f_a and with f0, the share of other updates
keeping the f0 label, and the batch shares of the f_a and f0 labels.

Split calibration (`rich_point.py`), harm (%) / gain, d = v2 deep - v1:

| Setting | blend v1 | blend v2 deep | d gain | learned (CV) |
|---|---|---|---|---|
| CIFAR N=20 | 4.7 / 4.45 | 7.3 / 5.49 | +1.04 +- 0.52 | 8.8 / 4.79 |
| CIFAR N=64 | 4.1 / 5.63 | 4.2 / 6.01 | +0.38 +- 0.12 | 7.8 / 5.72 |
| CIFAR N=160 | 8.1 / 5.95 | 4.6 / 6.20 | +0.25 +- 0.10 | 10.5 / 5.63 |
| CIFAR held-out | 7.5 / 6.12 | 6.7 / 6.31 | +0.20 +- 0.08 | 9.7 / 5.97 |
| Digits TTA N=160 | 4.9 / 6.59 | 6.3 / 6.71 | +0.12 +- 0.18 | 8.6 / 6.73 |
| Digits replace N=160 | 5.9 / 6.12 | 4.2 / 6.06 | -0.06 +- 0.20 | 8.9 / 5.97 |
| Digits replace held-out | 7.6 / 5.28 | 7.2 / 5.51 | +0.23 +- 0.10 | 14.2 / 5.54 |

Cross-fitted (`combo.py`), gain difference against the cross-fitted learned
selector at alpha = 0.1:

| Setting | CF blend v1 | CF blend v2 deep |
|---|---|---|
| CIFAR N=20 / 64 / 160 | -0.15 / +0.20 / +0.10 | +0.85 +- 0.55 / +0.33 +- 0.09 / +0.21 +- 0.09 |
| Digits TTA N=20 / 64 / 160 | +0.57 / -0.42 / -0.05 | +0.68 +- 0.37 / -0.22 +- 0.20 / +0.24 +- 0.14 |
| Digits replace N=20 / 64 / 160 | +1.27 / -0.19 / -0.15 | +1.55 +- 1.12 / -0.07 +- 0.42 / -0.08 +- 0.09 |

- Richer point features raise the gain on CIFAR in every setting; with
  cross-fitting they put CAG-blend ahead of the learned selector at equal
  alpha on CIFAR (significant at N = 64 and 160), with a harm rate 2.7-4.4
  points lower. On the digit menus the effect is within noise.
- Selecting by the Gamma = 1 estimate inside the certified set ("point")
  changes the gain by at most 0.06.

## 16. Ingredients that did not help (zero labels)

| Idea | Script | Result |
|---|---|---|
| Certify, then select the best (by point estimate, mid-margin or learned prediction) | `select_best.py` (pilot, 3 splits) | +0.0 to +0.4 at the same harm; the decomposition shows 0.1-2.0 points lost to non-deployment and 0.5-1.3 to the choice of update |
| Score ensembles (mean or max of blend, kNN strata, point model; one joint calibration) | `score_ensemble.py` (8 rep.) | within +-0.25 of cross-fitted blend in all 9 settings |
| EM re-estimation of the pattern prior on the test batch | `em_adapt.py` (pilot) | +0.4 on Digits TTA, -1.3 on CIFAR, does not repair the prior shift |
| Bagging the five fold models at test time | `fold_bag.py` (pilot) | -0.2 to -0.35 (each fold model sees 80 % of the data) |
| Augmentation consistency features (section 17) | `aug_eval.py` | +0.0 to +0.15 |
| Majority vote of the updates as an extra candidate | `vote_menu.py` (pilot) | oracle gain 5.51 -> 5.53 on CIFAR; not pursued |

## 17. Augmentation consistency (`aug_build.py`, `aug_eval.py`, 8 repetitions + 15 held-out corruptions)

A new CIFAR-10-C cache (same grid, deterministic seeds) stores the predictions
of f0 and of every adapted model on three views (horizontal flip, 3-pixel
shifts right and down); adapted models predict the views with the state
reached on the current mini-batch. Example (fog, severity 3): f0 accuracy is
96.8 % on points whose label is stable across views and 48.2 % otherwise;
bn 93.5 / 42.6 %, tent 92.7 / 45.9 %, pl 85.6 / 42.9 %.

Four point features (view consistency of f_a and of f0, f0 views voting for
the f_a label, f_a views voting for the f0 label) and three domain features
(mean consistency of f_a, of f0, and their difference) are given to CAG-blend
and to the learned selector alike. Cross-fitted, harm (%) / gain:

| Setting | blend | blend + aug | learned | learned + aug | oracle |
|---|---|---|---|---|---|
| N=20, alpha 0.1 | 3.9 / 5.45 | 6.0 / 5.44 | 12.8 / 5.40 | 10.5 / 5.64 | 6.91 |
| N=64, alpha 0.1 | 3.0 / 6.16 | 4.0 / 6.17 | 9.9 / 5.77 | 9.3 / 5.86 | 6.79 |
| N=160, alpha 0.1 | 2.8 / 6.13 | 4.4 / 6.19 | 10.7 / 5.83 | 9.8 / 5.88 | 6.65 |
| held-out corruption, alpha 0.1 | 2.3 / 6.27 | 3.7 / 6.40 | 10.3 / 6.09 | 10.0 / 6.11 | 6.95 |

- The signal is strong at the point level but largely redundant with the
  confidences already used: it adds 0.0-0.15 to either method.
- On this cache CAG-blend has 0.3-0.4 more gain than the learned selector at
  alpha = 0.1, with a harm rate 6-8 points lower.

## 18. Few target labels (`few_labels.py`, `veto_cal.py`, `few_label_baselines.py`, `hybrid_select.py`, `hybrid_ppi.py`)

Extension, not a zero-label result. Each rule may label up to k points per
test domain; the number in brackets is the mean number of labels spent.
Close prior work: PORTAL (Zhang et al., 2026) and DISCERN (Balachandran,
2026) also spend labels on disagreement points.

- veto: deploy CAG-blend's choice only if the k sampled flip labels of that
  update sum to > 0.
- select-flips: label k points of the union of flip sets, deploy the best
  plug-in estimate if > 0 (no CAG).
- certify, then choose with labels (hybrid G=1): restrict to updates whose
  Gamma = 1 estimate is > 0, label k points of their flip union, deploy the
  best label estimate if > 0.
- lcb variant (hybrid_ppi): the label estimate is corrected by the point
  model (difference estimator) and must exceed 1.28 standard errors.

| Setting | CAG-blend | veto k=20 | select-flips k=20 | certify + choose k=20 | + model-assisted lcb k=20 | oracle |
|---|---|---|---|---|---|---|
| CIFAR N=64 | 4.1 / 5.63 | 1.2 / 5.66 (8) | 9.3 / 5.44 (20) | 0.3 / 5.43 (7) | 0.1 / 4.88 | 6.66 |
| CIFAR N=160 | 8.1 / 5.95 | 1.2 / 6.02 (9) | 9.6 / 5.44 (20) | 0.5 / 5.88 (8) | 0.1 / 5.42 | 6.70 |
| Digits TTA N=64 | 9.0 / 6.20 | 0.7 / 6.34 (11) | 3.0 / 7.82 (18) | 2.2 / 7.66 (17) | 1.2 / 7.29 | 8.14 |
| Digits TTA N=160 | 4.9 / 6.59 | 0.5 / 6.62 (9) | 3.4 / 8.34 (18) | 2.7 / 8.13 (17) | 1.0 / 7.85 | 8.69 |
| Digits replace N=64 | 5.7 / 4.85 | 0.9 / 4.96 (8) | 10.0 / 7.35 (20) | 2.9 / 6.92 (16) | 0.9 / 6.43 | 8.55 |
| Digits replace N=160 | 5.9 / 6.12 | 0.7 / 6.19 (10) | 11.2 / 7.73 (20) | 2.9 / 7.30 (16) | 0.6 / 6.87 | 9.01 |
| CIFAR prior uniform -> skewed | 54.3 / -5.42 | 4.2 / 3.54 (15) | 7.8 / 3.20 (20) | 4.7 / 3.52 (13) | 0.8 / 3.09 | 4.34 |
| CIFAR batch 16 -> 128 | 11.0 / 6.76 | 2.7 / 7.18 (12) | 8.0 / 6.89 (20) | 2.7 / 7.17 (11) | 0.8 / 6.68 | 7.89 |
| Digits TTA photometric -> geometric | 15.1 / 5.66 | 2.0 / 5.84 (13) | 6.0 / 7.11 (20) | 5.1 / 6.91 (19) | 2.1 / 6.53 | 7.57 |
| Digits TTA batch >=64 -> <=16 | 19.6 / 6.47 | 1.7 / 7.60 (14) | 3.9 / 9.45 (19) | 4.0 / 9.27 (18) | 1.5 / 8.78 | 9.92 |
| Digits replace photometric -> geometric | 17.0 / 4.30 | 1.8 / 5.06 (11) | 13.1 / 6.07 (20) | 5.4 / 5.38 (16) | 3.3 / 5.04 | 7.48 |
| Digits replace one family -> two | 11.3 / 5.73 | 1.8 / 5.91 (11) | 9.8 / 7.76 (20) | 2.8 / 6.85 (17) | 0.8 / 6.32 | 9.13 |

(CAG-blend, veto and certify + choose from `hybrid_select.py`; the lcb column
from `hybrid_ppi.py` on the same splits.)

- The veto keeps harm at 0.5-4.2 % in all 15 settings of `hybrid_select.py`;
  its gain is never more than 0.07 below CAG-blend.
- Certify + choose raises the gain on the digit menus by 1.1-2.8 points over
  CAG-blend (81-94 % of the oracle in the seen settings) at harm 2.1-5.4 %; on CIFAR, where the
  updates differ little, it does not add gain. It spends fewer labels than
  direct selection, whose harm rate reaches 10-13 % in 3 of 15 settings.
- The model-assisted lcb variant keeps harm at or below 3.3 % everywhere
  (below 1 % in 10 of 15 settings) for 0.3-0.7 points of gain.
- Calibrating Gamma with the veto simulated on calibration domains
  (`veto_cal.py`) is unstable (Digits TTA 6.59 -> 7.54, CIFAR 5.95 -> 3.65) and
  is not recommended.
- The certify + choose rule at Gamma = 1 and the lcb variant have no
  finite-sample guarantee beyond the label check; their safety here is
  empirical.

## 19. Distributionally robust calibration (`robust_conformal.py`, 8 repetitions; 5 splits per shift)

Calibration at the level beta(rho) that keeps the harmful-deployment
probability below alpha = 0.1 for every test law within KL radius rho of the
calibration law (Cauchois et al., 2024). beta = 0.900, 0.949, 0.969, 0.983,
0.995 for rho = 0, 0.02, 0.05, 0.1, 0.2. Split calibration, harm (%) / gain;
both rules use the same robust level.

| Setting | rule | rho=0 | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|
| CIFAR N=160 | CAG-blend | 8.1 / 5.95 | 1.6 / 5.83 | 1.0 / 5.28 | 0.4 / 4.34 | 0.0 / 0.00 |
| | learned | 10.5 / 5.63 | 5.4 / 5.75 | 2.0 / 5.12 | 1.0 / 4.26 | 0.0 / 0.00 |
| Digits TTA N=160 | CAG-blend | 4.9 / 6.59 | 2.8 / 5.93 | 1.4 / 4.94 | 0.5 / 3.82 | 0.0 / 0.00 |
| | learned | 8.6 / 6.73 | 2.9 / 5.86 | 1.7 / 5.37 | 0.7 / 3.96 | 0.0 / 0.00 |
| Digits replace N=160 | CAG-blend | 5.9 / 6.12 | 2.1 / 5.13 | 1.4 / 4.52 | 1.2 / 3.74 | 0.0 / 0.00 |
| | learned | 8.9 / 5.97 | 4.2 / 5.22 | 1.6 / 4.28 | 0.9 / 3.51 | 0.0 / 0.00 |
| CIFAR N=64 | CAG-blend | 4.1 / 5.63 | 0.8 / 4.26 | 0.8 / 4.26 | 0.0 / 0.00 | 0.0 / 0.00 |
| CIFAR held-out | CAG-blend | 7.3 / 6.10 | 1.7 / 6.05 | 1.3 / 5.91 | 0.3 / 4.64 | 0.0 / 0.00 |
| | learned | 9.3 / 5.87 | 4.3 / 5.85 | 3.0 / 5.62 | 2.0 / 4.77 | 0.0 / 0.00 |
| Digits replace held-out | CAG-blend | 6.7 / 5.43 | 4.7 / 4.58 | 2.2 / 4.14 | 1.1 / 3.41 | 0.5 / 1.36 |
| | learned | 15.2 / 5.36 | 7.7 / 4.93 | 5.1 / 4.21 | 2.7 / 3.87 | 0.9 / 1.48 |
| CIFAR prior uniform -> skewed | CAG-blend | 52.7 / -5.04 | 45.2 / -3.49 | 45.2 / -3.49 | 15.2 / 1.48 | 0.0 / 0.00 |
| | learned | 62.4 / -8.21 | 57.1 / -7.13 | 53.3 / -6.40 | 47.1 / -5.36 | 0.0 / 0.00 |
| CIFAR batch 16 -> 128 | CAG-blend | 11.6 / 6.72 | 5.7 / 7.02 | 5.7 / 7.02 | 3.1 / 6.89 | 0.0 / 0.00 |
| | learned | 28.3 / 3.73 | 13.1 / 5.19 | 5.5 / 5.45 | 2.0 / 4.95 | 0.0 / 0.00 |
| Digits TTA photometric -> geometric | CAG-blend | 15.9 / 5.68 | 4.2 / 4.21 | 1.5 / 3.70 | 0.1 / 1.25 | 0.0 / 0.00 |
| | learned | 24.2 / 5.38 | 13.4 / 5.16 | 7.3 / 5.08 | 3.2 / 4.65 | 0.0 / 0.00 |
| Digits TTA batch >=64 -> <=16 | CAG-blend | 17.8 / 6.71 | 12.1 / 6.63 | 8.8 / 6.20 | 5.2 / 4.48 | 0.0 / 0.00 |
| | learned | 24.7 / 7.38 | 21.0 / 6.95 | 16.8 / 6.66 | 8.5 / 5.40 | 0.0 / 0.00 |
| Digits replace photometric -> geometric | CAG-blend | 18.2 / 4.14 | 12.1 / 4.08 | 6.5 / 3.96 | 3.8 / 3.69 | 0.0 / 0.00 |
| | learned | 35.0 / 2.76 | 27.7 / 3.00 | 18.2 / 3.30 | 9.8 / 3.15 | 0.0 / 0.00 |
| Digits replace one family -> two | CAG-blend | 12.3 / 5.92 | 8.1 / 5.17 | 5.2 / 4.66 | 2.6 / 3.41 | 0.0 / 0.00 |
| | learned | 18.7 / 6.40 | 12.5 / 5.84 | 9.8 / 5.26 | 3.7 / 4.13 | 0.0 / 0.00 |

- At rho = 0.05, CAG-blend is below alpha in 5 of 6 shift scenarios (all but
  the class-prior shift), the learned selector in 3 of 6; at rho = 0.1 the
  same holds with CAG-blend at 0.1-5.2 % on the five and the learned selector
  at 2.0-9.8 %. On the class-prior shift rho = 0.1 brings CAG-blend from
  52.7 % to 15.2 % (gain -5.04 -> +1.48) while the learned selector stays at
  47 %; only rho = 0.2 (no deployment) is safe there.
- In-distribution cost at rho = 0.05 with 80 calibration domains: 0.7-1.7
  points of gain (CIFAR 5.95 -> 5.28, Digits TTA 6.59 -> 4.94, Digits replace
  6.12 -> 4.52); held-out protocols lose 0.2-1.3.
- With 32 calibration domains (N = 64) the robust quantile is not estimable
  for rho >= 0.1 and the rule never deploys; rho = 0.02 and 0.05 coincide
  there because of the discreteness of the quantile.
- Robust calibration combines naturally with the support check of section 10,
  which handles the class-prior and batch-size shifts directly.

## 20. PORTAL-style paired admission (`portal_compare.py`, 8 repetitions; 2 per held-out group; 4 per shift)

PORTAL (Zhang, Wen, Li and Chen, 2026) deploys a challenger only if it makes
fewer errors than the incumbent on the labelled points (ties keep the
incumbent; with several challengers, the fewest errors wins). Reproduced with
its query rule "disagreement first" (points ranked by the number of distinct
labels among f0 and all candidates) and with uniform queries; k = 3 is its
default budget per batch, 12 its cap. Its Bayesian query allocation and
stopping rule are not reproduced. Harm (%) / gain (mean labels spent).

k = 20:

| Setting | CAG + veto | certify + choose | + lcb | PORTAL disagree-first | PORTAL uniform | oracle |
|---|---|---|---|---|---|---|
| CIFAR N=160 | 1.9 / 6.02 (9) | 0.5 / 5.88 (8) | 0.1 / 5.42 | 3.6 / 5.42 (20) | 11.0 / 5.19 | 6.70 |
| Digits TTA N=160 | 0.3 / 6.65 (9) | 2.7 / 8.13 (17) | 1.0 / 7.85 | 4.1 / 8.29 (20) | 3.6 / 7.44 | 8.69 |
| Digits replace N=160 | 0.6 / 6.24 (10) | 2.9 / 7.30 (16) | 0.6 / 6.87 | 12.2 / 7.59 (20) | 12.2 / 7.19 | 9.01 |
| Digits replace held-out | 1.5 / 5.48 (10) | 2.1 / 6.60 (16) | 0.5 / 6.12 | 13.6 / 7.18 (20) | 12.5 / 6.59 | 8.62 |
| CIFAR prior uniform -> skewed | 5.2 / 3.44 (15) | 4.7 / 3.52 (13) | 0.8 / 3.09 | 4.0 / 3.20 (20) | 9.7 / 2.85 | 4.34 |
| Digits replace photometric -> geometric | 1.8 / 5.03 (11) | 5.4 / 5.38 (16) | 3.3 / 5.04 | 17.4 / 5.37 (20) | 14.4 / 5.55 | 7.48 |
| Digits replace one family -> two | 1.5 / 5.87 (11) | 2.8 / 6.85 (17) | 0.8 / 6.32 | 14.6 / 7.18 (20) | 13.8 / 6.72 | 9.13 |

k = 3 (PORTAL's default):

| Setting | CAG-blend (0 labels) | CAG + veto | certify + choose | PORTAL disagree-first | oracle |
|---|---|---|---|---|---|
| CIFAR N=160 | 8.1 / 5.95 | 2.3 / 4.61 (1) | 0.7 / 4.36 (1) | 12.8 / 2.72 (3) | 6.70 |
| Digits TTA N=160 | 4.9 / 6.59 | 0.8 / 6.24 (2) | 4.0 / 7.01 (3) | 5.1 / 7.51 (3) | 8.69 |
| Digits replace N=160 | 5.9 / 6.12 | 1.2 / 5.70 (2) | 4.0 / 6.18 (2) | 19.4 / 5.61 (3) | 9.01 |
| CIFAR prior uniform -> skewed | 54.3 / -5.42 | 6.8 / 2.14 (2) | 7.5 / 2.18 (2) | 13.0 / 1.30 (3) | 4.34 |
| Digits replace photometric -> geometric | 17.0 / 4.30 | 2.5 / 4.13 (2) | 5.4 / 4.37 (2) | 23.7 / 3.26 (3) | 7.48 |

- Over all 15 settings at k = 20, PORTAL exceeds alpha in 5 (all on the
  replacement menu, 12.2-17.4 %); certify + choose stays at or below 5.4 %
  and its lcb variant at or below 3.3 %. PORTAL's gain is 0.0-0.6 points
  higher on the digit menus and 0.1-0.5 lower on CIFAR; it always spends the
  full budget, our rules 7-19 labels.
- At k = 3, PORTAL exceeds alpha in 10 of 15 settings (up to 23.7 %); on
  CIFAR all three-label rules earn less than zero-label CAG-blend, and
  PORTAL earns 2.6-2.7 points against 4.1-4.5 for certify + choose.
- Our rules are safer because CAG removes candidates before any label is
  spent; PORTAL is competitive in gain when the candidates differ strongly.

## 21. Certified set + PORTAL-style admission (`cert_portal.py`, 8 repetitions; 2 per held-out group; 4 per shift)

S = updates whose Gamma = 1 estimate under CAG-blend is positive; if S is
empty, keep f0 and spend no labels. Otherwise label the k points with the
most disagreement among f0 and S, and deploy the member of S with the fewest
errors if it makes at least m fewer errors than f0. Harm (%) / gain (labels).

| Setting | PORTAL k=20 | certify + choose k=20 | cert+PORTAL m=1 | cert+PORTAL m=2 | oracle |
|---|---|---|---|---|---|
| CIFAR N=160 | 3.6 / 5.42 (20) | 0.5 / 5.88 (8) | 0.4 / 5.25 | 0.4 / 4.72 | 6.70 |
| Digits TTA N=160 | 4.1 / 8.29 (20) | 2.7 / 8.13 (17) | 2.7 / 8.13 | 1.1 / 8.10 | 8.69 |
| Digits replace N=160 | 12.2 / 7.59 (20) | 2.9 / 7.30 (16) | 3.8 / 7.18 | 2.3 / 7.12 | 9.01 |
| Digits replace held-out | 13.6 / 7.18 (20) | 2.1 / 6.60 (16) | 3.9 / 6.51 | 1.8 / 6.40 | 8.62 |
| CIFAR prior uniform -> skewed | 4.0 / 3.20 (20) | 4.7 / 3.52 (13) | 3.0 / 3.31 | 2.3 / 3.12 | 4.34 |
| Digits replace photometric -> geometric | 17.4 / 5.37 (20) | 5.4 / 5.38 (16) | 7.3 / 5.29 | 3.5 / 5.32 | 7.48 |

- m = 2 has the lowest harm in every setting (at most 4.2 % over all 15), but
  0.03-0.22 points less gain than certify + choose on the digit menus and
  0.4-1.2 less on CIFAR. A safer option, not a better one.

## 22. Point-wise candidates (`point_combo.py`, `point_combo_split.py`, `point_gate.py`, `point_gate_rich.py`; 6 repetitions, 2 per held-out group)

For every flipped point i and update a, CAG-blend gives d_a(i) = P(h = +1) -
P(h = -1) (the Gamma = 1 value) and the bound Delta^-_Gamma(i, a). Two
point-wise predictors are added to the menu as black-box candidates:
- gated update f_{a|0}: f_a where d_a(i) > 0, f0 elsewhere (one per update);
- point-wise combination: f_{a*(i)} with a*(i) = argmax_a d_a(i) where that
  maximum is positive, f0 elsewhere.
Their lower bound is the sum of Delta^-_Gamma over the points they change;
all candidates are calibrated together with the grid-sup rule, so validity is
that of Corollary 1. Their true gain can exceed the best single update.

v1 point model (`point_combo.py`, single updates + combination, vs CAG-blend):

| Setting | CAG-blend | + combination | diff | learned (CV) | oracle single | oracle combination |
|---|---|---|---|---|---|---|
| CIFAR N=64 | 2.4 / 5.63 | 0.6 / 5.41 | -0.22 | 7.5 / 5.76 | 6.74 | 7.55 |
| CIFAR N=160 | 9.0 / 5.98 | 4.8 / 6.92 | +0.94 | 12.0 / 5.67 | 6.80 | 7.97 |
| CIFAR held-out | 7.5 / 6.12 | 4.8 / 7.31 | +1.19 | 9.7 / 5.97 | 6.89 | 8.08 |
| Digits TTA N=160 | 4.9 / 6.60 | 5.1 / 6.85 | +0.25 | 8.8 / 6.90 | 8.72 | 7.86 |
| Digits replace N=160 | 5.1 / 5.97 | 5.1 / 5.92 | -0.05 | 9.6 / 6.04 | 9.00 | 7.50 |
| Digits replace held-out | 7.6 / 5.28 | 6.3 / 4.89 | -0.39 | 14.2 / 5.54 | 8.62 | 6.63 |

- At N = 20 the combination loses 1.1 points on CIFAR and up to 1.1 on Digits.
- On the digit menus the v1 point model ranks flipped points poorly: the
  oracle of the combination (6.6-7.9) is below the best single update
  (8.2-9.0), so point-wise candidates cannot win there.
- Choosing a*(i) with one half of the reference domains and bounding with
  the other (`point_combo_split.py`) removes the winner's-curse bias but
  halves the data of both models; single-split smoke tests were not better
  on Digits and the variant was not run in full.

v2 deep point model (`point_gate_rich.py`, rich_point features, 500 trees).
Harm (%) / gain; diff = gate + combination v2 deep minus single v1.

| Setting | single v1 (CAG-blend) | gate+comb v1 | single v2 deep | gate v2 deep | gate+comb v2 deep | diff | oracle single | oracle gate v2 deep |
|---|---|---|---|---|---|---|---|---|
| CIFAR N=64 | 2.4 / 5.63 | 1.0 / 5.48 | 3.1 / 6.06 | 4.9 / 7.51 | 2.1 / 7.71 | +2.08 +- 0.52 | 6.74 | 8.82 |
| CIFAR N=160 | 9.0 / 5.98 | 3.3 / 6.73 | 4.5 / 6.29 | 6.2 / 8.92 | 6.9 / 9.48 | +3.50 +- 0.07 | 6.80 | 9.66 |
| CIFAR held-out | 7.5 / 6.12 | 2.7 / 7.11 | 6.7 / 6.31 | 5.8 / 9.00 | 7.5 / 9.53 | +3.41 +- 0.27 | 6.89 | 9.66 |
| Digits TTA N=64 | 9.3 / 6.24 | 6.2 / 5.87 | 6.6 / 6.07 | 6.1 / 5.78 | 6.5 / 5.97 | -0.27 +- 0.44 | 8.20 | 7.60 |
| Digits TTA N=160 | 4.9 / 6.60 | 6.2 / 6.87 | 5.3 / 6.63 | 4.9 / 6.01 | 3.9 / 6.24 | -0.37 +- 0.22 | 8.72 | 8.19 |
| Digits TTA held-out | 7.7 / 6.26 | 6.8 / 6.36 | 8.5 / 6.35 | 8.8 / 6.33 | 9.3 / 6.59 | +0.33 +- 0.09 | 8.22 | 7.63 |
| Digits replace N=64 | 6.0 / 5.03 | 4.1 / 3.61 | 6.1 / 5.08 | 4.9 / 4.31 | 6.4 / 4.79 | -0.24 +- 0.75 | 8.62 | 7.70 |
| Digits replace N=160 | 5.1 / 5.97 | 4.8 / 4.97 | 4.4 / 6.09 | 5.3 / 5.76 | 5.2 / 6.17 | +0.20 +- 0.36 | 9.00 | 8.31 |
| Digits replace held-out | 7.6 / 5.28 | 8.1 / 4.97 | 7.2 / 5.51 | 8.8 / 5.68 | 8.1 / 5.97 | +0.69 +- 0.21 | 8.62 | 7.74 |

- On CIFAR the point-wise candidates with the v2 deep model earn 7.7-9.5
  points, 2.1-3.5 more than CAG-blend (+37 % to +59 %) and 1.0-2.7 more than
  the best single update chosen with hindsight; harm stays at or below 7.5 %.
  On the same splits the CV-tuned learned selector earns 5.67-5.97 on CIFAR.
- On the digit menus the point-wise candidates help on the held-out
  corruptions (+0.33, +0.69) and lose up to 0.37 at N = 64 and on Digits TTA.
- Harm stays below alpha = 10 % for every rule in this table.

## 23. Choosing whole-update or point-wise candidates on the reference domains (`point_select.py`, `point_select_rich.py`; 6 repetitions, 2 per held-out group)

The variant (single v1 = CAG-blend, gate+comb v1, single v2 deep, gate+comb
v2 deep) is chosen by 3-fold cross-validation on the reference domains R
only: models and reference laws refitted without the held-out fold,
grid-sup calibration on the out-of-fold scores, largest mean realised gain.
The chosen variant is then calibrated on C and applied to T, so C is not
used for the choice and the guarantee of the calibration step is unchanged.
Choices count single v1 / gate+comb v1 / single v2 deep / gate+comb v2 deep.

| Setting | CAG-blend | selected | diff | choices |
|---|---|---|---|---|
| CIFAR N=64 | 2.4 / 5.63 | 2.3 / 7.11 | +1.47 +- 0.49 | 1/0/2/3 |
| CIFAR N=160 | 9.0 / 5.98 | 6.9 / 9.48 | +3.50 +- 0.07 | 0/0/0/6 |
| CIFAR held-out | 7.5 / 6.12 | 7.5 / 9.53 | +3.41 +- 0.27 | 0/0/0/30 |
| Digits TTA N=64 | 9.3 / 6.24 | 6.9 / 5.95 | -0.29 +- 0.42 | 2/0/0/4 |
| Digits TTA N=160 | 4.9 / 6.60 | 4.7 / 6.43 | -0.17 +- 0.19 | 1/1/2/2 |
| Digits TTA held-out | 7.7 / 6.26 | 7.8 / 6.47 | +0.20 +- 0.08 | 6/6/6/14 |
| Digits replace N=64 | 6.0 / 5.03 | 6.9 / 5.11 | +0.09 +- 0.55 | 1/1/2/2 |
| Digits replace N=160 | 5.1 / 5.97 | 4.9 / 6.20 | +0.23 +- 0.17 | 2/0/0/4 |
| Digits replace held-out | 7.6 / 5.28 | 8.2 / 5.97 | +0.69 +- 0.21 | 0/1/0/31 |

- The selected rule gains 1.5-3.5 points on CIFAR and is within noise of
  CAG-blend or better on the digit menus (-0.29 +- 0.42 and -0.17 +- 0.19
  are the only losses). Harm stays at or below 8.2 % in all nine settings.
- With the v1 model only (`point_select.py`: single, gate, gate+comb) the
  choice gains 0.3-0.9 on CIFAR but loses up to 0.59 on the digit menus.
- Prior art on point-wise fallback: Traeuble et al. 2021 (Bayesian per-sample
  update decision, no guarantee), gated fusion (Lai et al. 2023, gate trained
  with labels), Sheng and Lu 2026 (white-box regression signals, route the
  riskiest 10 % to the old model, no guarantee), SPIBB (Laroche et al. 2019,
  baseline kept where data are scarce, reinforcement learning). Conformal
  routers (e.g. Conformal Arbitrage, Overman and Bayati 2025) bound a
  per-query loss under exchangeability; none certifies the net gain of a
  point-wise predictor over the baseline across domains.

## 24. Fast rule comparison on cached splits (`prep_cache.py`, `rules_fast.py`; 6 repetitions, 2 per held-out group, 130 splits)

Every split is scored once (point models v1 and v2 deep, 5-fold out-of-fold
scores on R); 45 rules are then calibrated and evaluated on the cache.
Harm (%) / gain (difference to CAG-blend `single v1`, with standard error).

| Setting | CAG-blend | loose gate t=-0.1 k=0.5 | Bonferroni choice d=0.05 | oracle single |
|---|---|---|---|---|
| CIFAR N=64 | 2.4 / 5.63 | 5.9 / 8.41 (+2.78 +- 0.16) | 6.9 / 8.32 (+2.69 +- 0.32) | 6.74 |
| CIFAR N=160 | 9.0 / 5.98 | 3.1 / 8.94 (+2.96 +- 0.13) | 6.2 / 9.51 (+3.52 +- 0.08) | 6.80 |
| CIFAR held-out | 7.5 / 6.12 | 5.5 / 8.50 (+2.38 +- 0.25) | 7.5 / 9.49 (+3.38 +- 0.26) | 6.89 |
| Digits replace N=64 | 6.0 / 5.03 | 7.5 / 5.72 (+0.69 +- 0.35) | 6.0 / 5.03 (+0.00) | 8.62 |
| Digits replace N=160 | 5.1 / 5.97 | 7.4 / 6.69 (+0.72 +- 0.13) | 4.7 / 5.94 (-0.03 +- 0.13) | 9.00 |
| Digits replace held-out | 7.6 / 5.28 | 8.8 / 5.93 (+0.65 +- 0.18) | 9.7 / 6.13 (+0.86 +- 0.18) | 8.62 |
| Digits TTA N=64 | 9.3 / 6.24 | 9.6 / 6.29 (+0.05 +- 0.18) | 9.3 / 6.24 (+0.00) | 8.20 |
| Digits TTA N=160 | 4.9 / 6.60 | 5.4 / 6.64 (+0.04 +- 0.14) | 5.7 / 6.62 (+0.02 +- 0.02) | 8.72 |
| Digits TTA held-out | 7.7 / 6.26 | 7.2 / 6.34 (+0.08 +- 0.08) | 8.2 / 6.28 (+0.02 +- 0.03) | 8.22 |

- "loose gate": for every update a, the gated update that removes the flips
  with d_a(i) <= -0.1 (v2 deep scores) competes with the whole updates; half
  of the excess of its bound over the whole update is credited. It is the
  only one of the 45 rules that is never below CAG-blend (worst +0.04). It
  was chosen on these splits; see `prereg_modern.md` for the check on new
  worlds.
- Gap to the best update in hindsight, pooled over splits (gain lost on
  domains where nothing is deployed + gain lost by deploying a weaker
  update): CIFAR 0.95 = 0.37 + 0.58 (loose gate exceeds the oracle by 1.8);
  Digits replace 3.37 = 2.39 + 0.98; Digits TTA 2.01 = 1.18 + 0.84.
- Choosing, among candidates with a positive discounted bound, the one with
  the largest Gamma = 1 estimate: +3.0 to +3.3 (CIFAR), +0.74 to +0.82
  (replace), +0.08 to +0.17 (TTA), harm <= 9.1 %. Exploratory.
- Consensus candidates (change a prediction only where all, a majority or at
  least two updates agree, 400 digit and 300 CIFAR worlds): on Digits TTA the
  precision of the flips rises from 0.80 to 0.82-0.85 and the mean gain does
  not (5.9-6.7 against 6.6-6.8 for single updates); on the replacement menu
  they lose most of the gain of the one good update (1.0-1.8 against 6.3).
  On CIFAR the unanimous candidate gains +2.65 on average while every single
  update loses (precision 0.64 against 0.46). Not pursued further.
- Improvement of the loose gate over CAG-blend per test domain, by the mean
  gain of the menu updates on that domain: no monotone relation (CIFAR +1.85
  for menus losing more than 10 points, +5.80 for -3 to 0, +2.76 above +3;
  replacement menu +0.2 to +1.9, rising with the menu's gain; TTA menu about
  0). The improvement needs both removable harmful flips and a point model
  that recognises them (correlation of d and h: CIFAR 0.63-0.71, replace
  0.47-0.55, TTA 0.39-0.40). On the 1 % of TTA domains whose menu loses more
  than 10 points the loose gate is 0.71 below CAG-blend.

## 25. Point-wise masks, nested choice and learned choice (`prep_aux.py`, `rules_mask.py`, `rules_choose.py`; same 130 splits + 24 splits of the EATA/SAR menu)

`prep_aux.py` stores the flip-set gain of every flip point, so any mask can
be evaluated on the cache (checked: the cached whole and gated gains are
reproduced exactly on 2800 domain-update pairs). Difference to CAG-blend.

| Setting | loose gate | loose fixed | harm of loose fixed |
|---|---|---|---|
| CIFAR N=64 / N=160 / held-out | +2.78 / +2.96 / +2.38 | +3.00 / +3.43 / +3.24 | 7.5 / 5.7 / 6.5 % |
| Digits replace N=64 / N=160 / held-out | +0.69 / +0.72 / +0.65 | +0.88 / +0.81 / +0.84 | 8.5 / 7.9 / 9.0 % |
| Digits TTA N=64 / N=160 / held-out | +0.05 / +0.04 / +0.08 | +0.19 / +0.07 / +0.19 | 8.5 / 5.1 / 9.1 % |
| EATA/SAR menu N=64 / N=160 / held-out | +2.94 / +2.37 / +2.16 | +3.29 / +3.26 / +3.23 | 8.6 / 6.3 / 6.5 % |

- "loose fixed" chooses one candidate per domain (largest discounted bound
  at Gamma = 1) and certifies only that candidate. The rule is nested in
  Gamma, so the grid-sup score equals the threshold at which harm occurs and
  calibration is not more conservative than needed. It is above the loose
  gate in all 12 settings. It was proposed after the first results on the
  EATA/SAR menu, so that menu is not a clean test for it.
- A strict gate (d > 0.3) as an extra candidate, consensus masks and the
  average of the v1 and v2 deep scores do not help (up to -2.0 on the digit
  menus when the strict candidate is credited fully).
- Choosing among certified candidates with a gain regressor fitted on the
  out-of-fold reference domains is worse than choosing by the bound in most
  settings (e.g. CIFAR N=64 +2.39 against +3.00; Digits replace N=64 -0.38).
  Choosing the candidate with the largest realised gain (not a rule) would
  add +0.5 to +0.7 on CIFAR, +2.7 to +3.0 on the replacement menu and +0.8
  to +1.9 on the TTA menu over "loose fixed": the choice matters, but the
  available label-free features do not predict it.

## 26. Variants of the nested rule (`rules_fixed.py`; 130 + 42 splits)

Difference to the nested rule `loose fixed` (choose at Gamma = 1, t = -0.1,
kappa = 0.5), over the 12 buckets (9 settings and the EATA/SAR menu).

| Variant | range of differences | max harm |
|---|---|---|
| choose among candidates certifiable at grid index I1+3 / I1+6 / I1+9 | -0.12 to +0.03 | 11.3 / 9.0 / 9.1 % |
| choose among candidates certifiable at the out-of-fold calibrated index | -0.17 to +0.06 | 11.0 % |
| same, choose by the bound at that index | -6.9 to -0.02 | 11.2 % |
| t = -0.2 / t = 0 | -0.40 to +0.07 / -0.37 to +0.10 | 10.1 / 11.1 % |
| kappa = 0.25 / kappa = 0.75 | -0.14 to +0.11 / -0.25 to +0.04 | 10.1 / 10.4 % |
| choice by a per-candidate line gain ~ a + b * bound fitted out of fold | -0.41 to +0.20 | 12.3 % |
| point-wise combination of the menu as an extra candidate (2 splits) | up to -1.3 on the replacement menu | |

- None is better across settings; t = -0.1, kappa = 0.5 is at or near the
  best point, so the nested rule needs no tuning.
- On CIFAR the calibrated index on the reference domains is near the bottom
  of the grid (mean 0-9, I1 = 13), on the digit menus near Gamma = 1
  (12.5-15.7).
- The combined candidate wins the choice at Gamma = 1 but its bound falls
  quickly with Gamma, so it is often not certified and nothing is deployed.

## 27. Ablation, alpha sweep and subgroups (`rules_extra.py`; 172 splits)

Rules: `nested whole` = whole updates only, chosen once at Gamma = 1 (nesting
alone); `loose gate` = whole and gated candidates re-chosen at every Gamma
(gating alone); `nested + gate` = both (`loose fixed`); `oracle single` = best
whole update or f0 picked with the labels. Cells: gain difference to CAG-blend
in points (harm rate % in brackets), alpha = 0.1.

| Bucket | CAG-blend harm / gain | nested whole | loose gate | nested + gate | oracle single |
|---|---|---|---|---|---|
| cifar_modern heldout | 4.7 / 6.23 | +0.17 (6.2) | +2.16 (7.8) | +3.23 (6.5) | +0.73 |
| cifar_modern N=160 | 3.6 / 5.95 | +0.13 (5.8) | +2.37 (6.5) | +3.26 (6.3) | +0.76 |
| cifar_modern N=64 | 4.7 / 5.42 | +0.46 (3.7) | +2.94 (5.9) | +3.29 (8.6) | +1.45 |
| cifar heldout | 7.5 / 6.12 | +0.20 (6.5) | +2.38 (5.5) | +3.24 (6.5) | +0.77 |
| cifar N=160 | 9.0 / 5.98 | +0.28 (4.8) | +2.96 (3.1) | +3.43 (5.7) | +0.82 |
| cifar N=64 | 2.4 / 5.63 | +0.43 (3.1) | +2.78 (5.9) | +3.00 (7.5) | +1.11 |
| digits_replace heldout | 7.6 / 5.28 | +0.35 (7.5) | +0.65 (8.8) | +0.84 (9.0) | +3.34 |
| digits_replace N=160 | 5.1 / 5.97 | +0.17 (4.6) | +0.72 (7.4) | +0.81 (7.9) | +3.04 |
| digits_replace N=64 | 6.0 / 5.03 | +0.05 (6.1) | +0.69 (7.5) | +0.88 (8.5) | +3.59 |
| digits_tta heldout | 7.7 / 6.26 | +0.14 (10.2) | +0.08 (7.2) | +0.19 (9.1) | +1.96 |
| digits_tta N=160 | 4.9 / 6.60 | +0.10 (5.4) | +0.04 (5.4) | +0.07 (5.1) | +2.11 |
| digits_tta N=64 | 9.3 / 6.24 | +0.09 (8.4) | +0.05 (9.6) | +0.19 (8.5) | +1.96 |

- Gating gives most of the gain (CIFAR +2.2 to +3.0), nesting adds +0.1 to
  +0.9 on top, and the two together are the best rule in all 12 buckets.
- On CIFAR the nested rule beats the best whole update picked with the
  labels by 2.2-2.6 points: removing harmful flips inside an update is worth
  more than picking the right update. On the digit menus the oracle is still
  2-3.6 points ahead.

Alpha sweep (harm % / gain, CAG-blend vs nested + gate):

| Bucket | alpha 0.05 | alpha 0.2 |
|---|---|---|
| cifar_modern heldout | 2.0/6.26 vs 4.8/9.22 | 14.7/5.94 vs 6.5/9.46 |
| cifar_modern N=160 | 1.7/6.03 vs 3.9/8.86 | 16.7/5.71 vs 6.3/9.21 |
| cifar_modern N=64 | 3.1/5.06 vs 3.4/7.49 | 8.4/6.04 vs 9.0/8.75 |
| cifar heldout | 2.2/6.02 vs 3.5/9.24 | 13.2/5.84 vs 6.5/9.36 |
| cifar N=160 | 2.0/5.86 vs 3.8/9.14 | 15.8/5.60 vs 6.2/9.42 |
| cifar N=64 | 0.4/3.76 vs 2.0/7.26 | 6.2/5.97 vs 10.7/8.74 |
| digits_replace heldout | 5.4/4.69 vs 5.4/5.22 | 18.6/5.98 vs 17.8/6.83 |
| digits_replace N=160 | 2.0/5.04 vs 2.3/5.52 | 16.8/6.46 vs 17.2/7.44 |
| digits_replace N=64 | 1.7/3.84 vs 1.5/3.73 | 11.6/5.67 vs 17.2/6.47 |
| digits_tta heldout | 3.9/5.85 vs 4.3/6.09 | 19.7/6.44 vs 19.1/6.69 |
| digits_tta N=160 | 2.5/5.81 vs 3.1/6.23 | 13.3/7.30 vs 15.1/7.52 |
| digits_tta N=64 | 2.2/3.95 vs 3.1/5.26 | 17.7/6.51 vs 16.4/6.67 |

- Harm stays at or below alpha in every bucket and level (largest excess:
  5.4 % at alpha 0.05 on the held-out replacement split, same for CAG-blend;
  held-out splits are not exchangeable).
- The nested rule is ahead in 23 of 24 cells; the exception is digits_replace
  N=64 at alpha 0.05 (-0.11).
- On CIFAR at alpha 0.2 the nested rule does not use the extra budget: its
  threshold is already at the bottom of the grid at alpha 0.1.

Subgroups (true label prior x batch size, alpha = 0.1): the guarantee is
marginal, and both rules exceed alpha in some groups. Largest group harm of
the nested rule: 14.7 % (cifar_modern N=64, skewed, batch 128; CAG-blend
5.2 %), 11.5 % (cifar N=64, uniform, batch 16; CAG-blend 0.0 %), 11.1 %
(digits_replace heldout, skewed, batch 8). CAG-blend reaches 12.1 %
(digits_tta N=64, uniform, batch 8). Held-out groups (corruption families)
whose harm rate exceeds alpha, nested vs CAG-blend: 2 vs 1 of 15
(cifar_modern), 3 vs 4 of 15 (cifar), 5 vs 4 of 16 (replace), 5 vs 3 of 16
(tta).

## 28. Point model with label-transition rates (`pair_point.py`, `rules_v3.py`; 172 splits)

v3 adds to the v2 deep features, for every flip point, the smoothed rates
(harmful, neutral, beneficial) of its (f0 label -> update label) pair on the
reference domains, computed out of fold (5 folds, shrinkage M = 10 to the
update's prior), plus the log count. Same HGB settings and strata blend as
v2 deep. Nested rule (t = -0.1, kappa = 0.5) with each point model; gain
difference to CAG-blend (+- s.e. over splits), harm %, and corr(d, h) of the
Gamma = 1 point score with the flip label on the test domains.

| Bucket | corr v2 / v3 | nested v2 deep | nested v3 |
|---|---|---|---|
| cifar_modern heldout | 0.672 / 0.686 | +3.23 +- 0.25 (6.5) | +3.40 +- 0.26 (6.7) |
| cifar_modern N=160 | 0.702 / 0.722 | +3.26 +- 0.22 (6.3) | +3.62 +- 0.20 (5.6) |
| cifar_modern N=64 | 0.672 / 0.691 | +3.29 +- 0.43 (8.6) | +3.50 +- 0.50 (7.1) |
| cifar heldout | 0.673 / 0.684 | +3.24 +- 0.24 (6.5) | +3.37 +- 0.33 (6.3) |
| cifar N=160 | 0.708 / 0.729 | +3.43 +- 0.09 (5.7) | +3.76 +- 0.09 (6.3) |
| cifar N=64 | 0.684 / 0.700 | +3.00 +- 0.17 (7.5) | +3.25 +- 0.18 (6.9) |
| digits_replace heldout | 0.496 / 0.530 | +0.84 +- 0.16 (9.0) | +1.54 +- 0.21 (12.0) |
| digits_replace N=160 | 0.577 / 0.617 | +0.81 +- 0.14 (7.9) | +1.26 +- 0.17 (6.8) |
| digits_replace N=64 | 0.530 / 0.555 | +0.88 +- 0.42 (8.5) | +0.91 +- 0.32 (6.8) |
| digits_tta heldout | 0.318 / 0.417 | +0.19 +- 0.09 (9.1) | +0.83 +- 0.12 (9.7) |
| digits_tta N=160 | 0.457 / 0.564 | +0.07 +- 0.09 (5.1) | +1.04 +- 0.20 (6.8) |
| digits_tta N=64 | 0.425 / 0.466 | +0.19 +- 0.13 (8.5) | +0.30 +- 0.13 (6.4) |

- v3 is ahead in all 12 buckets; the largest change is on the digit TTA menu
  (+0.07 -> +1.04 at N = 160, +0.19 -> +0.83 held out), where the label pair
  separates harmful from beneficial flips that the confidence features do not.
- The gain from v3 grows with N (more reference counts per label pair).
- Held-out replacement split: harm 12.0 % (CAG-blend 7.6 %), above alpha;
  held-out splits are not exchangeable, and v2 deep was 9.0 %.
- v3 was designed after looking at these settings; the clean test is the
  frozen protocol on new data.

## 29. Few labelled domains, shift scenarios and the support check (`rules_extra.py`, `rules_v3.py`, `rules_support.py`)

N = 20: 6 splits per setting. Shift scenarios (stress.py): R and C from the
source condition only, T from the target condition, 3 splits each; no target
domains in calibration, so the conformal guarantee does not apply. Support
check (`support_check.ood_flags`): flagged test domains keep f0 ("abstain b",
flag rate about b under exchangeability). Harm % / gain, alpha = 0.1.

| Bucket | oracle single | CAG-blend | nested (v2 deep) | nested (v3) | flagged (b=0.05) | CAG-blend, abstain 0.1 | nested, abstain 0.05 | nested, abstain 0.1 |
|---|---|---|---|---|---|---|---|---|
| cifar_modern seen N=20 | 6.95 | 8.4 / 4.83 | 5.0 / 6.17 | 5.7 / 6.53 | 0 % | 8.2 / 4.38 | 5.0 / 6.17 | 4.9 / 5.72 |
| cifar_modern shift batch 128->16 | 6.39 | 0.7 / 4.97 | 7.6 / 8.42 | 9.3 / 8.82 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| cifar_modern shift batch 16->128 | 7.53 | 5.8 / 6.70 | 7.3 / 9.43 | 6.0 / 9.70 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| cifar_modern shift prior uniform->skewed | 4.40 | 47.3 / -4.67 | 72.9 / -6.09 | 71.1 / -3.95 | 78 % | 1.8 / 0.46 | 9.8 / 0.64 | 1.6 / 0.51 |
| cifar_modern shift severity low->high | 12.70 | 4.2 / 11.09 | 2.5 / 14.58 | 2.5 / 15.29 | 22 % | 2.8 / 4.72 | 2.2 / 8.82 | 1.1 / 7.14 |
| cifar seen N=20 | 6.85 | 5.2 / 4.37 | 5.4 / 6.64 | 6.0 / 7.10 | 0 % | 3.9 / 3.89 | 5.4 / 6.64 | 5.4 / 6.03 |
| cifar shift batch 128->16 | 5.90 | 0.7 / 4.44 | 24.7 / 5.20 | 17.8 / 7.07 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| cifar shift batch 16->128 | 7.89 | 6.0 / 7.09 | 9.1 / 9.80 | 8.2 / 10.11 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| cifar shift prior uniform->skewed | 4.34 | 41.3 / -2.92 | 75.8 / -6.06 | 73.1 / -3.75 | 72 % | 2.4 / 0.36 | 13.6 / 1.67 | 2.7 / 0.40 |
| cifar shift severity low->high | 12.46 | 4.4 / 10.71 | 2.5 / 14.32 | 3.6 / 14.88 | 19 % | 3.3 / 4.79 | 2.5 / 9.17 | 1.7 / 7.36 |
| digits_replace seen N=20 | 8.71 | 10.2 / 3.71 | 10.4 / 3.64 | 9.4 / 3.68 | 0 % | 9.5 / 2.66 | 10.4 / 3.64 | 9.6 / 2.66 |
| digits_replace shift batch >=64 -> <=16 | 9.63 | 4.9 / 6.17 | 3.9 / 5.98 | 3.5 / 6.41 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| digits_replace shift one family->two | 9.13 | 10.0 / 5.75 | 15.5 / 7.12 | 14.3 / 7.70 | 16 % | 5.7 / 2.36 | 11.7 / 4.93 | 9.0 / 3.51 |
| digits_replace shift photometric->geometric | 7.48 | 20.1 / 4.29 | 35.1 / 4.32 | 33.0 / 4.90 | 19 % | 11.7 / 1.42 | 28.1 / 1.98 | 19.9 / 1.32 |
| digits_tta seen N=20 | 8.30 | 9.6 / 4.00 | 4.3 / 3.94 | 8.0 / 4.37 | 0 % | 8.4 / 3.00 | 4.3 / 3.94 | 3.8 / 2.97 |
| digits_tta shift batch >=64 -> <=16 | 9.92 | 17.7 / 6.69 | 16.5 / 6.97 | 22.6 / 7.45 | 100 % | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| digits_tta shift one family->two | 9.03 | 10.6 / 6.76 | 13.9 / 7.20 | 20.2 / 8.00 | 13 % | 7.2 / 3.31 | 11.2 / 5.12 | 10.4 / 3.72 |
| digits_tta shift photometric->geometric | 7.57 | 22.3 / 5.54 | 22.9 / 5.41 | 32.1 / 5.94 | 17 % | 14.1 / 2.05 | 18.0 / 2.35 | 14.1 / 2.11 |

In-distribution cost of the check (same splits as above; seen buckets include the extra repetitions finished so far):

| Bucket | flagged (b=0.05) | CAG-blend | nested | nested, abstain 0.05 | nested, abstain 0.1 |
|---|---|---|---|---|---|
| cifar_modern heldout (n=30) | 8 % | 4.7 / 6.23 | 6.5 / 9.46 | 6.0 / 7.81 | 5.8 / 6.76 |
| cifar_modern seen N=160 (n=6) | 5 % | 3.6 / 5.95 | 6.3 / 9.21 | 5.8 / 8.29 | 5.6 / 8.02 |
| cifar_modern seen N=64 (n=11) | 4 % | 6.2 / 5.48 | 7.4 / 8.55 | 7.2 / 7.88 | 6.9 / 7.13 |
| cifar heldout (n=30) | 7 % | 7.5 / 6.12 | 6.5 / 9.36 | 5.8 / 8.06 | 5.5 / 7.30 |
| cifar seen N=160 (n=12) | 4 % | 7.3 / 5.89 | 6.2 / 9.16 | 6.2 / 8.57 | 6.0 / 7.95 |
| cifar seen N=64 (n=12) | 2 % | 4.5 / 5.64 | 6.2 / 8.52 | 6.2 / 8.10 | 6.0 / 7.30 |
| digits_replace heldout (n=32) | 11 % | 7.6 / 5.28 | 9.0 / 6.12 | 7.6 / 4.29 | 6.7 / 3.26 |
| digits_replace seen N=160 (n=12) | 5 % | 6.8 / 6.08 | 7.6 / 6.62 | 7.0 / 5.77 | 6.6 / 4.81 |
| digits_replace seen N=64 (n=12) | 4 % | 6.4 / 4.82 | 6.6 / 5.25 | 6.2 / 4.58 | 5.4 / 3.80 |
| digits_tta heldout (n=32) | 11 % | 7.7 / 6.26 | 9.1 / 6.46 | 7.8 / 4.15 | 6.7 / 3.16 |
| digits_tta seen N=160 (n=12) | 4 % | 5.0 / 6.57 | 7.1 / 6.82 | 6.4 / 5.96 | 6.0 / 4.60 |
| digits_tta seen N=64 (n=12) | 4 % | 9.0 / 6.09 | 8.2 / 6.20 | 7.6 / 5.06 | 7.3 / 4.15 |

- N = 20: the nested rule still adds +1.3 (cifar_modern) and +2.3 (cifar)
  points; on the digit menus it is level with CAG-blend (-0.07 to +0.37 with
  v3, within one standard error).
- Without target domains in calibration the nested rule amplifies the
  failures of CAG-blend: batch 128 -> 16 on CIFAR 24.7 % harm (CAG-blend
  0.7 %), prior uniform -> skewed 73-76 % (41-47 %), photometric -> geometric
  on the replacement menu 35 % (20 %). Severity low -> high is benign (harm
  2.5 %, +3.5 points).
- The support check flags every domain under batch-size shift and 72-78 %
  under prior shift (beta = 0.05); with it the nested rule has 0 % harm under
  batch shift and 1.6-13.6 % under prior shift (beta 0.1 / 0.05).
- It does not catch the geometric-corruption shift on the digit menus (17-19 %
  flagged; harm stays 18-28 % for the nested rule and 12-14 % for CAG-blend).
  This family has no label-free signature in the domain features.
- Price in distribution at beta = 0.05: 4-11 % of domains flagged; nested gain
  drops by 0.3-2.3 points (CIFAR 9.16 -> 8.57 at N = 160; most on the
  held-out splits) but stays 1.6-2.7 points above CAG-blend without the check
  on CIFAR, and falls 0.2-2.1 points below it on the digit menus.

## 30. Twelve splits per seen bucket and a learning curve in N (`prep_cache.py 12`, NS=240; `rules_v3.py seen__`)

Seen buckets now have 12 splits (N = 20 and N = 240: 6). Gain difference to
CAG-blend +- s.e. over splits, harm % in brackets, and the two-sided paired
t-test p-value (df = splits - 1). N = 240 leaves 60 test domains per split.

| Bucket | splits | CAG-blend harm / gain | nested v2 deep | p | nested v3 | p |
|---|---|---|---|---|---|---|
| cifar seen N=20 | 6 | 5.2 / 4.37 | +2.27 +- 0.99 (5.4) | 0.07 | +2.74 +- 0.76 (6.0) | 0.02 |
| cifar seen N=64 | 12 | 4.5 / 5.64 | +2.88 +- 0.11 (6.2) | 2e-11 | +3.14 +- 0.12 (6.0) | 2e-11 |
| cifar seen N=160 | 12 | 7.3 / 5.89 | +3.28 +- 0.10 (6.2) | 4e-12 | +3.61 +- 0.09 (6.1) | 3e-13 |
| cifar seen N=240 | 6 | 6.9 / 5.86 | +2.92 +- 0.15 (6.9) | 6e-06 | +3.35 +- 0.20 (5.8) | 1e-05 |
| cifar_modern seen N=20 | 6 | 8.4 / 4.83 | +1.34 +- 0.76 (5.0) | 0.1 | +1.70 +- 0.56 (5.7) | 0.03 |
| cifar_modern seen N=64 | 12 | 6.0 / 5.54 | +2.99 +- 0.23 (7.3) | 5e-08 | +3.18 +- 0.27 (5.9) | 1e-07 |
| cifar_modern seen N=160 | 12 | 2.8 / 5.90 | +3.22 +- 0.13 (6.3) | 4e-11 | +3.58 +- 0.13 (6.0) | 1e-11 |
| cifar_modern seen N=240 | 6 | 4.2 / 5.44 | +3.33 +- 0.23 (6.7) | 3e-05 | +3.68 +- 0.23 (6.1) | 2e-05 |
| digits_replace seen N=20 | 6 | 10.2 / 3.71 | -0.06 +- 0.51 (10.4) | 0.9 | -0.03 +- 0.63 (9.4) | 1 |
| digits_replace seen N=64 | 12 | 6.4 / 4.82 | +0.44 +- 0.31 (6.6) | 0.2 | +0.40 +- 0.27 (4.4) | 0.2 |
| digits_replace seen N=160 | 12 | 6.8 / 6.08 | +0.54 +- 0.24 (7.6) | 0.04 | +1.31 +- 0.16 (7.7) | 4e-06 |
| digits_tta seen N=20 | 6 | 9.6 / 4.00 | -0.06 +- 1.09 (4.3) | 1 | +0.37 +- 1.05 (8.0) | 0.7 |
| digits_tta seen N=64 | 12 | 9.0 / 6.09 | +0.11 +- 0.12 (8.2) | 0.4 | +0.30 +- 0.08 (5.5) | 0.002 |
| digits_tta seen N=160 | 12 | 5.0 / 6.57 | +0.26 +- 0.10 (7.1) | 0.03 | +0.97 +- 0.12 (7.6) | 8e-06 |

- With 12 splits the CIFAR differences at N = 64 and 160 have p < 1e-6 and the digit TTA
  difference at N = 160 rises from +0.26 (v2 deep, p = 0.03) to +0.97 (v3).
  On the replacement menu at N = 64 the nested rule is not distinguishable
  from CAG-blend (+0.40 +- 0.27).
- Learning curve on CIFAR (v3, gain): 7.10 (N = 20), 8.78 (64), 9.49 (160),
  9.21 (240); CAG-blend 4.37, 5.64, 5.89, 5.86. Most of the benefit is there
  by N = 64; N = 240 does not improve further (fewer, so noisier, test
  domains).
- Harm stays at or below 7.7 % in every seen bucket with v3 (N = 20: up to 9.4 %).

## 31. Run time of the point-wise rule (`runtime_point.py`, one CPU thread, 1000 images, 4 updates)

| Step | ms |
|---|---|
| Offline: fit v2 deep point model, 100 reference domains | 50448 |
| Score one test domain (point features, class probabilities, bounds on the 30-point grid; 1837 flip points) | 123 |
| Nested decision given the bounds | 0.1 |

Measured while other jobs shared the machine, so these are upper bounds. Per
test domain the rule costs about 8 % of one ResNet-20 forward pass over the
same images (1486 ms, section 6); the point model is fitted once offline.

## 32. Ten-method menu and harder streams (`tta_modern.py`, `cifar10c_modern.py`, `join_menus.py`; `rules_extra.py`, `rules_support.py`, `rules_v3.py`)

Menus: `cifar_modern10` = bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a,
cotta on the standard CIFAR-10-C grid (300 worlds); `cifar_wild` = the first
six on mixed-corruption streams (three corruptions per world, severities 3
and 5, batch 4 or 16, uniform, skewed or class-sorted label order, 300
worlds); `cifar_wild10` = all ten on the same streams. alpha = 0.1, harm /
gain; 6 splits per seen bucket, 2 per held-out corruption.

| Bucket | CAG-blend | nested + gate (v2) | nested + gate (v3) | oracle single |
|---|---|---|---|---|
| cifar_modern10 seen N=64 | 6.6 / 6.22 | 4.7 / 9.03 | 5.2 / 9.54 | 8.75 |
| cifar_modern10 seen N=160 | 6.5 / 7.05 | 4.0 / 9.75 | 4.0 / 10.02 | 8.65 |
| cifar_modern10 held-out | 6.7 / 7.24 | 5.5 / 9.98 | 4.2 / 9.98 | 8.86 |
| cifar_wild seen N=64 | 5.3 / 1.17 | 6.8 / 2.74 | 8.1 / 3.52 | 1.90 |
| cifar_wild seen N=160 | 7.7 / 1.12 | 7.4 / 3.25 | 8.1 / 3.87 | 1.65 |
| cifar_wild10 seen N=64 | 2.4 / 1.96 | 4.0 / 2.51 | 4.8 / 3.18 (+1.22 +- 0.42) | 4.96 |
| cifar_wild10 seen N=160 | 1.5 / 2.39 | 2.4 / 3.17 | 7.6 / 4.41 (+2.02 +- 0.46) | 4.76 |

- With ten methods the nested rule gains 2.7 to 2.8 points over CAG-blend at
  lower harm and exceeds the best single update chosen with the labels.
- On the six-method streams most updates hurt (sorted labels: 43 to 50
  points lost); the nested rule still gains 2.3 to 2.9 times as much as
  CAG-blend and beats the oracle single update, because the gate keeps the
  safe flips of harmful updates.
- Held-out corruptions of `cifar_modern10`: 3 of 15 groups above alpha for
  the nested rule, 2 for CAG-blend. Worst subgroup (skewed, batch < 64):
  8.7 % against 7.3 %.
- Support check (beta = 0.05) on these in-distribution splits flags 2 to 10 %
  of the test domains and costs 0.05 to 0.3 points with the fallback to
  CAG-blend.

## 33. Label-free baselines on the same cached splits (`baselines_cached.py`; all 342 splits with v3 bounds)

Best external rule per bucket among CAG conformal, ATC and confidence
(conformal), learned selector (conformal), risk monitor, Dis2 finite critic
and DISCERN, restricted to harm <= 12 %; harm / gain at alpha = 0.1.

| Bucket | best external | CAG-blend | nested + gate (v3) | oracle single |
|---|---|---|---|---|
| cifar seen N=64 | CAG conformal 5.9 / 4.28 | 4.5 / 5.64 | 6.0 / 8.78 | 6.77 |
| cifar seen N=160 | learned selector 6.7 / 5.47 | 7.3 / 5.89 | 6.1 / 9.49 | 6.60 |
| cifar held-out | learned selector 7.0 / 5.96 | 7.5 / 6.12 | 6.3 / 9.49 | 6.89 |
| cifar_modern seen N=160 | learned selector 6.0 / 5.21 | 2.8 / 5.90 | 6.0 / 9.48 | 6.57 |
| cifar_modern held-out | learned selector 6.8 / 5.89 | 4.7 / 6.23 | 6.7 / 9.63 | 6.96 |
| cifar_wild10 seen N=160 | learned selector 6.9 / 2.69 | 1.5 / 2.39 | 7.6 / 4.41 | 4.76 |
| digits_tta seen N=20 | Dis2 finite critic 8.8 / 5.62 | 9.6 / 4.00 | 8.0 / 4.37 | 8.30 |
| digits_tta seen N=160 | CAG conformal 6.0 / 6.79 | 5.0 / 6.57 | 7.6 / 7.54 | 8.59 |
| digits_replace seen N=160 | CAG conformal 9.2 / 5.86 | 6.8 / 6.08 | 7.7 / 7.39 | 8.95 |
| digits_replace held-out | learned selector 10.2 / 5.51 | 7.6 / 5.28 | 12.0 / 6.82 | 8.62 |

- On every CIFAR bucket the nested rule leads the best external rule by 3.3
  to 4 points. On digits the lead is 0.2 to 1.5 points, and with N = 20 on
  the TTA menu the Dis2 critic is ahead by 1.25 points.
- ATC, confidence and the risk monitor rarely reach a positive gain under
  the conformal threshold; DISCERN never deploys.
- Under the prior shift (uniform -> skewed) all update rules fail (CAG-blend
  41 to 47 %, nested 71 to 73 %); only the risk monitor and the confidence
  rules stay below alpha, with gains under 0.5. Under photometric ->
  geometric shift on digits the same holds. The nested rule needs the
  support check there (section 29).

## 34. Group-conditional calibration, per-split means (`rules_mondrian.py`, re-run)

Per-split means (section 27 pooled the domains). alpha = 0.1; harm / gain,
worst true group (label prior x batch size).

| Bucket | nested, marginal | nested, by batch | nested, batch x prior |
|---|---|---|---|
| cifar_modern seen N=64 | 8.6 / 8.71, worst 14.7 | 5.7 / 7.99, worst 11.0 | 2.0 / 2.74, worst 7.5 |
| cifar seen N=64 | 7.5 / 8.63, worst 11.5 | 4.4 / 8.08, worst 7.3 | 1.6 / 3.27, worst 3.2 |
| cifar seen N=160 | 5.7 / 9.41, worst 8.7 | 5.4 / 9.30, worst 8.7 | 4.4 / 9.01, worst 5.8 |
| cifar held-out | 6.5 / 9.36, worst 8.7 | 6.2 / 9.35, worst 8.7 | 5.3 / 9.31, worst 8.0 |
| digits_replace held-out | 8.8 / 6.25, worst 11.1 | 9.7 / 6.21, worst 12.9 | 9.4 / 6.15, worst 12.6 |

- Calibrating by batch size costs at most 0.7 points and keeps the worst
  CIFAR group at or below 11 %.
- Batch x prior needs enough calibration domains: at N = 160 it costs about
  0.4 points and brings the worst group under 6 %; at N = 64 the gain falls
  to a third.
- On the digits replacement menu with held-out families no grouping brings
  the worst group below 11 %.

## 35. Sensitivity of the nested rule (`rules_sens.py`; all cached splits with v3 bounds, alpha = 0.1)

One setting varied at a time around t = -0.1, kappa = 0.5 (v3 point model,
M = 10). Harm (%) / gain.

| Bucket | t=-0.3 | t=-0.2 | t=-0.1 | t=0 | t=0.1 | kappa=0 | kappa=0.25 | kappa=0.75 | kappa=1 |
|---|---|---|---|---|---|---|---|---|---|
| cifar seen N=160 | 9 / 8.96 | 9 / 9.29 | 6 / 9.49 | 4 / 9.37 | 4 / 8.91 | 6 / 9.50 | 6 / 9.50 | 6 / 9.49 | 6 / 6.11 |
| cifar held-out | 9 / 9.14 | 7 / 9.38 | 6 / 9.49 | 4 / 9.36 | 4 / 8.94 | 6 / 9.48 | 6 / 9.46 | 6 / 9.48 | 6 / 6.22 |
| cifar_modern seen N=160 | 9 / 8.74 | 9 / 9.21 | 6 / 9.48 | 4 / 9.39 | 3 / 8.93 | 6 / 9.47 | 6 / 9.47 | 6 / 9.48 | 5 / 6.07 |
| cifar_wild10 seen N=160 | 6 / 3.76 | 7 / 4.20 | 8 / 4.41 | 6 / 4.42 | 5 / 4.42 | 3 / 6.82 | 8 / 5.03 | 7 / 3.98 | 4 / 3.07 |
| digits_tta seen N=160 | 7 / 7.44 | 8 / 7.53 | 8 / 7.54 | 8 / 7.61 | 8 / 7.50 | 7 / 7.55 | 7 / 7.54 | 8 / 7.48 | 8 / 7.37 |
| digits_replace seen N=160 | 7 / 7.23 | 7 / 7.21 | 8 / 7.39 | 9 / 7.48 | 7 / 7.18 | 7 / 7.09 | 7 / 7.25 | 7 / 7.33 | 8 / 6.85 |
| digits_replace held-out | 11 / 6.55 | 11 / 6.64 | 12 / 6.82 | 14 / 6.86 | 15 / 6.76 | 14 / 6.53 | 12 / 6.72 | 12 / 6.89 | 8 / 5.97 |

- For t in [-0.2, 0] and kappa in [0.25, 0.75] the gain moves by at most
  0.3 points on CIFAR and digits at N = 160; the defaults are not a sharp
  optimum. kappa = 1 (no credit for the gated candidate's excess) removes
  the gate and loses about 3.4 points on CIFAR.
- Exception: on the ten-method streams kappa matters (gain 6.82 at kappa = 0,
  5.03 at 0.25, 4.41 at 0.5, 3.98 at 0.75). With N = 64 or 20, kappa = 0
  is worse on CIFAR (7.94 and 3.06), so no single kappa is best everywhere.
- Higher t (removing fewer flips) lowers harm and, beyond 0, also the gain.

## 36. Self-tuning and localised calibration (`rules_local.py`; all cached splits with v3 bounds, alpha = 0.1)

Self-tuned = nested rule with (t, kappa), or CAG-blend, chosen on the
out-of-fold reference domains by a two-fold swap. "local H" = weighted
conformal threshold with a Gaussian kernel on label-free domain features
(bandwidth H x the median nearest-neighbour distance among reference
domains). "mass H/m" = global threshold, abstain when the kernel mass of the
calibration domains around the test domain is below m (keeps the marginal
guarantee). Harm / gain.

| Bucket | CAG-blend | self-tuned | local H=4 | local H=6 | mass 3/3 | mass 4/3 |
|---|---|---|---|---|---|---|
| cifar seen N=64 | 4.5 / 5.64 | 5.7 / 8.76 | 2.4 / 7.48 | 3.6 / 8.47 | 5.6 / 8.39 | 5.7 / 8.70 |
| cifar seen N=160 | 7.3 / 5.89 | 5.7 / 9.48 | 3.9 / 8.99 | 5.1 / 9.47 | 5.7 / 9.36 | 5.7 / 9.48 |
| cifar seen N=20 | 5.2 / 4.37 | 6.0 / 7.10 | 1.8 / 0.90 | 4.8 / 3.29 | 6.0 / 6.44 | 6.0 / 7.10 |
| cifar held-out | 7.5 / 6.12 | 5.7 / 9.47 | 4.0 / 8.00 | 5.5 / 9.46 | 5.7 / 8.83 | 5.7 / 9.47 |
| cifar_modern held-out | 4.7 / 6.23 | 6.3 / 9.62 | 5.7 / 8.82 | 6.3 / 9.56 | 6.3 / 8.98 | 6.3 / 9.60 |
| cifar_wild10 N=64 | 2.4 / 1.96 | 3.3 / 4.20 | 2.3 / 3.94 | 2.8 / 4.03 | 3.3 / 4.20 | 3.3 / 4.20 |
| cifar_wild10 N=160 | 1.5 / 2.39 | 3.2 / 6.78 | 2.5 / 6.40 | 3.2 / 6.63 | 3.1 / 6.74 | 3.2 / 6.78 |
| digits_tta seen N=160 | 5.0 / 6.57 | 7.3 / 7.61 | 4.9 / 5.77 | 6.2 / 7.40 | 6.8 / 6.13 | 7.1 / 7.32 |
| digits_tta held-out | 7.7 / 6.26 | 9.1 / 7.02 | 5.7 / 4.69 | 7.7 / 6.55 | 7.5 / 4.55 | 8.8 / 6.08 |
| digits_replace held-out | 7.6 / 5.28 | 13.7 / 6.80 | 11.1 / 6.16 | 12.6 / 6.68 | 13.5 / 6.26 | 13.7 / 6.80 |
| cifar shift prior | 41.3 / -2.92 | 73.1 / -3.74 | 2.2 / -0.11 | 29.1 / -1.16 | 4.7 / -0.00 | 19.1 / -0.22 |
| cifar_modern shift prior | 47.3 / -4.67 | 71.1 / -3.57 | 0.2 / 0.02 | 11.3 / -0.32 | 1.3 / 0.06 | 8.0 / -0.16 |
| cifar shift batch 128->16 | 0.7 / 4.44 | 23.3 / 6.33 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| cifar shift severity low->high | 4.4 / 10.71 | 3.9 / 14.91 | 2.8 / 9.92 | 3.1 / 14.77 | 3.9 / 11.86 | 3.9 / 14.91 |
| digits_tta one family->two | 10.6 / 6.76 | 21.1 / 8.00 | 6.1 / 2.78 | 9.6 / 5.66 | 14.3 / 3.03 | 18.4 / 5.02 |
| digits_tta photometric->geometric | 22.3 / 5.54 | 31.4 / 5.94 | 22.0 / 2.35 | 28.1 / 4.88 | 25.0 / 2.34 | 29.5 / 3.12 |

- Self-tuning matches the fixed nested rule everywhere (within 0.2) and adds
  2.4 points on the ten-method wild streams at N = 160 (4.41 -> 6.78, above
  the best single method, 4.76). Without a gate it raises harm under batch
  shift (nested 9-18% -> 23-26%).
- The mass gate (H = 3, m = 3) removes the batch-size and label-prior
  failures on CIFAR (73% -> 4.7%, 71% -> 1.3%, batch shift -> 0) at a cost
  of 0.1-0.7 points in distribution on CIFAR and none on the wild streams.
  On Digits it costs 1.5-2.5 points (below CAG-blend). H = 4, m = 3 is free
  on CIFAR but leaves 8-19% harm under prior shift. The density-rank gate
  (conformal p-value of the local density) was weaker in a smoke test and
  was dropped.
- Geometric corruptions are not fixed by any variant (22-33% harm).
- The weighted (local) threshold with H = 4 also blocks the shifts but costs
  more in distribution and abstains almost always at N = 20.

## 37. Learning-rate menus (9 updates: Tent, EATA, SAR x three learning rates; alpha = 0.1)

Worlds: `cifar10c_modern_lr_worlds.pkl` (no-shift splits, 6 seen splits per N
and 30 held-out) and `cifar10c_wild_lr_worlds.pkl` (wild streams, 10 seen
splits per N). The pair-point sweep over M (`rules_sens.py`) was run for the
wild streams only; the no-shift cache has the default M = 10 only.
Cells: harm % / gain (points), rule vs CAG-blend difference in brackets.

| Rule | wild N=64 | wild N=160 | no-shift N=64 | no-shift N=160 | held-out |
|---|---|---|---|---|---|
| conf plug-in | 93.1 / -33.95 | 92.6 / -33.71 | 51.8 / -4.31 | 54.5 / -4.58 | 52.0 / -4.20 |
| ATC plug-in | 93.7 / -34.24 | 93.4 / -34.09 | 52.8 / -4.44 | 55.5 / -4.70 | 53.0 / -4.33 |
| always best-on-cal | 77.4 / -16.81 | 78.0 / -16.48 | 59.9 / -1.60 | 60.8 / -1.64 | 59.3 / -1.42 |
| learned selector (conformal) | 5.8 / 0.70 | 5.6 / 1.04 | 3.0 / 4.55 | 6.7 / 5.16 | 8.3 / 5.66 |
| risk monitor (conformal) | 6.8 / -1.55 | 8.6 / -2.04 | 3.2 / 5.31 | 6.1 / 5.01 | 3.7 / 5.59 |
| CAG-blend | 4.4 / 1.10 | 5.3 / 1.23 | 4.0 / 5.65 | 4.3 / 5.86 | 6.2 / 6.03 |
| nested + gate (v3) | 7.2 / 3.39 (+2.29) | 7.5 / 4.05 (+2.82) | 6.4 / 8.71 (+3.06) | 6.0 / 9.44 (+3.58) | 7.2 / 9.53 (+3.49) |
| self-tuned | 6.8 / 3.19 | 7.4 / 4.03 | 6.1 / 8.56 | 6.3 / 9.43 | 7.5 / 9.44 |
| self-tuned, safe mode H=3 m=3 | 6.7 / 3.18 | 7.3 / 3.92 | 6.1 / 8.55 | 6.3 / 9.17 | 7.5 / 8.88 |
| oracle single | 0.0 / 2.00 | 0.0 / 1.92 | 0.0 / 6.85 | 0.0 / 6.74 | 0.0 / 6.96 |

- With nine candidate learning rates the plug-in selectors deploy a harmful
  update in 52-94% of domains; the nested rule stays below alpha in every
  bucket and its gain exceeds the oracle single update (best fixed learning
  rate chosen with test labels) by 1.4-2.1 points on the wild streams and
  1.9-2.7 points without shift. All nested-vs-CAG-blend p-values <= 1.1e-4.
- The strongest conformal baselines (learned selector, risk monitor) are
  valid but gain 2.7-4.9 points less than the nested rule.
- Self-tuning tracks the fixed nested rule (within 0.2 points). Safe mode
  costs 0-0.6 points here.

## 38. Learn then Test calibration (`ltt.py` via `baselines_cached.py`; learning-rate menus, alpha = delta = 0.1)

Every thresholded baseline and two of our rules are also calibrated by Learn
then Test on the calibration domains (binomial p-value of the harm
indicator, fixed sequence from the most conservative threshold or Gamma).
This bounds P(harm rate > alpha) by delta instead of the expected harm rate.
With fewer than 22 calibration domains nothing can be accepted, so N = 64
(32 calibration domains) is close to the limit. Rows without LTT are
unchanged from section 37 (checked line by line).
Cells: harm % / gain.

| Rule | wild N=64 | wild N=160 | no-shift N=64 | no-shift N=160 | held-out |
|---|---|---|---|---|---|
| conf (LTT) | 2.2 / -0.39 | 6.2 / -1.27 | 1.6 / 1.92 | 7.7 / 3.09 | 7.8 / 2.98 |
| learned selector (LTT) | 0.0 / 0.00 | 4.8 / 1.05 | 0.0 / 0.00 | 4.8 / 5.19 | 8.2 / 5.60 |
| risk monitor (LTT) | 2.1 / -0.40 | 5.6 / -1.16 | 2.6 / 4.49 | 9.6 / 4.89 | 7.3 / 5.47 |
| CAG-blend (LTT) | 0.7 / 0.50 | 0.7 / 1.01 | 1.1 / 4.62 | 2.6 / 5.93 | 3.2 / 6.09 |
| nested + gate (v3, LTT) | 1.5 / 1.90 | 3.9 / 3.84 | 0.6 / 6.97 | 5.0 / 9.30 | 6.8 / 9.48 |
| nested + gate (v3), conformal | 7.2 / 3.39 | 7.5 / 4.05 | 6.4 / 8.71 | 6.0 / 9.44 | 7.2 / 9.53 |

- Under the same LTT calibration the nested rule beats the best LTT baseline
  by 1.9-4.1 points (wild 1.90 vs 0.00 and 3.84 vs 1.05; no-shift 6.97 vs
  4.49, 9.30 vs 5.19 and 9.48 vs 5.60).
- At N = 160 LTT costs the nested rule 0.1-0.2 points; at N = 64 it costs
  1.5-1.7 points because 32 calibration domains leave little room.
- Held-out corruptions are not exchangeable with the calibration domains;
  there the learned selector and the risk monitor exceed alpha on 8-9 of 30
  splits even with LTT, the nested rule on 3 of 30.

## 39. Prior shift covered by calibration (`stress.py` scenarios "prior skew-covered A->B" and "B->A"; CIFAR-10-C, 4-update menu, 5 splits each)

R and C hold every uniform domain and the skewed domains of one half of the
corruptions (A = gaussian_noise, impulse_noise, glass_blur, zoom_blur, frost,
brightness, elastic_transform, jpeg_compression; B = the other seven); T holds
the skewed domains of the other half. 220-230 reference domains, 70-80 test
domains per split. Outputs: `*_shift__cifar__.txt` / `.json`. Harm (%) /
gain at alpha = 0.1; "splits > alpha" in brackets.

| Rule | uniform -> skewed (3 splits) | skew-covered A->B | skew-covered B->A |
|---|---|---|---|
| nested + gate (v3) | 73.1 / -3.75 | 2.9 / 7.81 (0/5) | 10.2 / 7.70 (3/5) |
| nested + gate (v3, LTT) | 73.1 / -3.75 | 1.4 / 7.45 (0/5) | 8.0 / 7.43 (2/5) |
| self-tuned | 73.1 / -3.74 | 2.3 / 7.82 | 9.2 / 7.73 |
| self-tuned, mass 3/3 | 4.7 / -0.00 | 1.7 / 7.44 | 8.8 / 6.03 |
| CAG-blend | 41.3 / -2.92 | 1.7 / 3.44 (0/5) | 13.5 / 2.61 (2/5) |
| learned selector (conformal) | 74.9 / -11.40 | 2.6 / 3.32 (0/5) | 16.8 / 1.79 (5/5) |
| CAG conformal | 34.0 / -2.22 | 15.1 / 0.78 (5/5) | 19.3 / 0.70 (5/5) |
| conf (LTT) | 2.0 / 0.36 | 2.6 / 0.80 (0/5) | 7.2 / -0.48 (0/5) |
| atc (LTT) | 2.0 / 0.37 | 3.7 / 0.37 (0/5) | 4.5 / 0.04 (0/5) |
| oracle single | 4.34 | 3.80 | 4.81 |

- Once skewed domains of other corruptions are in calibration, the nested rule
  goes from 73 % harm and a loss to 2.9 % and 10.2 % harm with 7.7-7.8 points
  gain, about twice the best single update chosen with labels.
- B->A sits at the limit (10.2 %, 3 of 5 splits above alpha): coverage of the
  shift type by other corruptions is close to, but not fully, exchangeable.
  The LTT variant stays at 8.0 % for 0.3 points.
- External rules either break alpha in the same scenario (CAG conformal,
  learned selector, conf conformal 12.0 %) or keep it with gains below one
  point (LTT confidence and ATC).
- Group-wise calibration (`rules_mondrian.py`, batch x label-free prior
  estimate) on the same splits: nested + gate (v3) 2.9 / 7.77 (A->B) and
  9.8 / 7.69 (B->A), no true group above alpha (worst 4.0 % and 10.0 %).
  It does not help when calibration has no skewed domain (73.1 / -3.75).
