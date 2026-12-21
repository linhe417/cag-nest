# Registered protocol: three more ACS tasks (tabular, natural shift)

Registered: 2026-12-18, before any world of these tasks was built and before
any decision rule was evaluated on them. Nothing of these tasks has been looked
at except the column headers of the PUMS files.

## Question

Does the ACS income result (protocol_acs.md: CAG-Nest avoids almost all harm,
small gains) hold for other prediction targets on the same census data, with
different features, base rates and source models?

## Data

ACS 1-year PUMS person files 2014, 2016, 2018 from census.gov, the same files
as protocol_acs.md (already downloaded). Built by
`experiments/acs_tasks_build.py` (TASK = employment, coverage or travel); the
ACSIncome code (`acs_build.py`) is not changed.

## Tasks

Features and targets follow the folktables tasks of Ding et al. (2021);
state and place-of-work codes are dropped because states are the domains.

- employment: target ESR = 1 (civilian employed, at work); people with
  16 < AGEP < 90 and PWGTP >= 1. Features AGEP, SCHL, MAR, RELP, DIS, ESP,
  CIT, MIG, MIL, ANC, NATIVITY, DEAR, DEYE, DREM, SEX, RAC1P.
- coverage: target PUBCOV = 1 (public health coverage); people with
  AGEP < 65, PINCP <= 30,000 and PWGTP >= 1. Features AGEP, SCHL, MAR, SEX,
  DIS, ESP, CIT, MIG, MIL, ANC, NATIVITY, DEAR, DEYE, DREM, PINCP, ESR, FER,
  RAC1P.
- travel: target JWMNP > 20 (commute longer than 20 minutes); people with
  AGEP > 16, PWGTP >= 1 and ESR = 1. Features AGEP, SCHL, MAR, SEX, DIS,
  ESP, MIG, RELP, RAC1P, CIT, OCCP (23 major groups as in acs_build.py),
  JWTR, POVPIP.

Categorical features are one-hot over fixed code lists with a missing-value
column; AGEP, SCHL, PINCP and POVPIP are also given as standardised numbers
with fixed constants, so every state and year uses the same encoding.

## Source model, worlds, menu

As protocol_acs.md, for each task separately:
- f0: MLP (3 blocks: linear, batch norm, ReLU; widths 256, 256, 128) trained
  on California 2014 (80 / 20 split, 20 epochs, Adam 1e-3, seed 0).
- Worlds: 50 states and DC except California x {2014, 2016, 2018} x batch
  size {16, 128} = 300 worlds of 1000 people each, random order (a state and
  year with fewer than 1000 eligible people is dropped and listed under
  Records; its worlds are not replaced). Held-out
  groups: the 9 census divisions. "rich" marks states whose share of positive
  labels (pooled over the three years) is above the median of the 50 states.
- Menu (10 updates): bn, tent, tent_hi, pl, eata, sar, lame, t3a, cotta
  (Gaussian-noise augmentation), em. Learning rates as on CIFAR. Rich worlds
  (accuracy proxies stored). No update is tuned on these data.

## Sanity check (stops the task, not a criterion)

The source model's validation accuracy (California 2014) must exceed the
majority-class rate of the validation set by at least 2 points. A task that
fails is not evaluated; it is reported as failed with its numbers, and it is
not replaced or re-tuned.

## Rules and splits

- Final method: self-tuned CAG-Nest (`rules_local.py`, row `self-tuned`),
  alpha = 0.1, exactly as in protocol_acs.md. Optional: safe mode
  (H = 3, m = 3).
- Comparisons: CAG-blend, every external method of `baselines_cached.py`,
  always deploying the update best on calibration, oracle single update
  (reference only).
- Splits: the official FlipBench splits of `scripts/run_rules_acs_full.sh`
  (seen N in {20, 64, 160, 240} x 20, each division held out twice, four
  shift scenarios x 5), the same splits the paper reports for ACS income.
  Names: acs_emp, acs_cov, acs_trv. The shift scenario named "income
  low->high states" uses the "rich" flag above, i.e. states with a low share
  of positive labels -> a high share (a class-prior shift).
- Run on NCI Gadi, CPU queue (`scripts/nci/73_acs_tasks.pbs`).

## Criteria (alpha = 0.1), for each task

1. Seen N = 64, N = 160 and held out: the final method has harm <= 10 % and
   gain >= CAG-blend - 0.1 in each bucket.
2. Seen N = 160 and held out: the final method's gain is at least that of the
   best external method with harm <= 12 %.
3. Shift: the final method has harm <= 10 % under the year and both batch
   shifts. Safe mode has harm <= 10 % in all four shift scenarios.

12 checks per task, 36 in all.

## Predictions (not criteria)

- Always adapting harms a large share of worlds for at least one update on
  every task.
- The final method's gain is positive on at least two of the three tasks.
- As on income, the low -> high positive-rate shift makes at least one rule
  without safe mode exceed 10 % harm.

## Records (not changes)

- 2026-12-18, NCI Gadi normal queue, 24 cores each (jobs 187126087-89): source models
  on California 2014: employment val 0.767 (majority 0.548), coverage 0.778
  (0.706), travel 0.614 (0.543); all pass the sanity check. No state and year
  has fewer than 1000 eligible people (smallest: Wyoming coverage 2018, 1896), so
  each task has 300 worlds. Mean f0 accuracy on the worlds: 0.780, 0.797, 0.628.
- Results (official splits; final method = self-tuned CAG-Nest; harm % / gain points):
  employment: seen N=64 1.2/0.00, N=160 3.9/0.01, held out 4.4/0.01; 12 of 12 checks pass.
  coverage: seen N=64 2.1/0.00, N=160 4.6/0.03, held out 5.4/0.01; 10 of 12 pass
  (fail: final method and safe mode under year 2014,2016->2018, harm 14.2 %).
  travel: seen N=64 2.4/0.70, N=160 6.2/1.22, held out 7.6/0.89; 6 of 12 pass
  (fail: N=64 gain below CAG-blend - 0.1 (0.82); gain below the learned selector
  (conformal) at N=160 (1.38) and held out (0.96); year shift, final 11.2 %
  and safe mode 10.8 %; safe mode under the low->high positive-rate shift 12.8 %).
  28 of 36 checks pass. Always deploying the update best on calibration harms
  67 %, 70 % and 45 % of the held-out worlds.
- These tasks are not reported in the paper (authors' decision, 2026-12-18); the
  outputs are kept in results/.

## Change log

(empty)
