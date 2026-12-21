# Pre-specified check on the modern CIFAR-10-C menu (written 2026-12-11 07:15, before any result on it)

Data: `results/cifar10c_modern_worlds.pkl` (300 new worlds; menu bn, tent,
tent_hi, pl, eata, sar; built by `cifar10c_modern.py`). None of the rules
below was tuned on these worlds.

Splits: the standard protocol of `prep_cache.py` (seen N = 64 and 160, 6
repetitions each; 15 held-out corruptions, 2 splits each), alpha = 0.1.

Primary rule: `loose gate t=-0.1 k=0.5` in `rules_fast.py` (gated updates at
threshold -0.1 under the v2 deep point model, half of the excess of their
bound over the whole update credited, competing with the whole updates).
Chosen on the 120 cached splits of the original settings as the rule with
the best worst-case difference to CAG-blend among 45 rules.

Secondary rule: `select: single v1 -> {all} d=0.05` (Bonferroni choice on
the reference domains).

Base: `single v1` (CAG-blend).

Success criteria for the primary rule, in each of the three buckets
(seen N=64, seen N=160, held-out):
1. mean gain difference to CAG-blend >= -0.1 points;
2. harmful-deployment rate <= 10 %;
3. reported: mean gain difference with its standard error.

## Result (2026-12-11 13:50, all 42 splits)

`rules_fast_cifar_modern.json`; harm / gain (difference to CAG-blend +- s.e.).

| Bucket | CAG-blend | Primary: loose gate | Secondary: Bonferroni choice | oracle single |
|---|---|---|---|---|
| seen N=64 (6) | 4.7 / 5.42 | 5.9 / 8.36 (+2.94 +- 0.39) | 7.3 / 8.40 (+2.98 +- 0.30) | 6.87 |
| seen N=160 (6) | 3.6 / 5.95 | 6.5 / 8.32 (+2.37 +- 0.26) | 6.9 / 9.46 (+3.51 +- 0.30) | 6.71 |
| held-out (30) | 4.7 / 6.23 | 7.8 / 8.39 (+2.16 +- 0.31) | 7.2 / 9.77 (+3.53 +- 0.28) | 6.96 |

Both rules meet both criteria in all three buckets (difference >= -0.1,
harm <= 10 %). An interim look at 12 of the 30 held-out splits had shown a
harm rate of 10.8 % for the primary rule; with all 30 splits it is 7.8 %.

Not pre-specified (proposed after the interim look): the nested rule
`loose fixed` of `rules_mask.py` gives 8.6 / 8.71 (+3.29 +- 0.43), 6.3 / 9.21
(+3.26 +- 0.22) and 6.5 / 9.46 (+3.23 +- 0.25) (`rules_mask_cifar_modern.json`).
