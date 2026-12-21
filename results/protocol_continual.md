# Protocol: continual test-time adaptation streams (registered 2026-12-18, before any world is built)

## Question

When the updates are never reset (continual TTA, as in CoTTA, RDumb and ROID),
an update's state carries errors from one shift to the next and some updates
collapse late in a stream. Does CAG-Nest stay safe when its domains are
segments of such streams, and when the labelled domains come from other
streams only?

## Data and source models

- CIFAR-10-C and CIFAR-100-C (Zenodo records of Hendrycks and Dietterich,
  2019; the same files as for the episodic CIFAR worlds) and ImageNet-C
  (Zenodo, the same files as for the episodic ImageNet-C worlds).
- f0: the CIFAR-10 ResNet-20 of the episodic CIFAR-10-C worlds, the CIFAR-100
  ResNet-26 of the episodic CIFAR-100-C worlds (the same checkpoint), and the
  torchvision ResNet-50 IMAGENET1K_V1 (SHA-256 prefix 0676ba61). No training.
- `experiments/continual_build.py`.

## Streams and worlds

- A stream visits the 15 corruptions once, in its own random order (seed
  fixed by the stream index), at one severity and one batch size; streams
  cycle through (severity 3, b 16), (5, 16), (3, 64), (5, 64). Each
  corruption contributes SEGMENT = 1024 images drawn without replacement from
  its test images at that severity, in random class order.
- 80 streams on each CIFAR dataset, 40 on ImageNet-C: 1200 and 600 worlds.
- Every update runs over the whole stream without reset; a world is one
  corruption segment with the predictions the update made while passing
  through it. Fields stream and pos (0-14) record where it came from. Group:
  the corruption.
- Menu (13): bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta (the ten
  methods of the episodic worlds, same learning rates) plus rdumb (eata reset
  to the source every 100 batches), roid and rmt (our re-implementations from
  the papers' descriptions; `tta_modern.py` lists what is omitted). Rich
  worlds; the AETTA estimate of a segment is the stream's moving average over
  that segment's batches.

## Evaluation

For each dataset, `scripts/run_rules.sh continual_<ds> continual_<ds>_rich_worlds.pkl
<menu> noshift`, alpha = 0.1, then `rules_review.py`, `rules_review_stats.py`
and `world_baselines.py`:

(a) Main, stream-grouped: SEEN_GROUP = stream, NS = 60,150 (4 and 10
labelled streams; reference and calibration domains take alternate streams),
REPS = 20, SPLITS = seen. Test worlds come from streams never labelled.

(b) Held out: SPLITS = heldout, HELDOUT_REPS = 2: one corruption is the test
group, the other corruptions give the reference and calibration domains. The
same streams appear on both sides, so this split is dependent; it is reported
as a stress test.

(c) For comparison with the episodic experiments: seen splits without
SEEN_GROUP, NS = 64,160, REPS = 20 (run under the name continual_<ds>_iid).

Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode
(H = 3, m = 3) optional.

## Sanity check (stops the experiment, not a criterion)

Mean f0 accuracy over all worlds (`merge` checks it): CIFAR-10-C within
[0.35, 0.85], CIFAR-100-C within [0.15, 0.70], ImageNet-C within
[0.12, 0.50]. Outside the range the data, labels or preprocessing are wrong.

## Criteria

1. (a) N = 150, on each dataset: the final method has harm <= 10 % and gain
   >= CAG-blend - 0.1.
2. (a) N = 60, on each dataset: the final method has harm <= 10 %.
3. (a) N = 150, on both datasets (CIFAR-10-C and ImageNet-C; see the change
   log): the final method's
   gain is at least that of the best external label-free method with
   harm <= 12 %.

## Predictions (not criteria)

- tent_hi and at least one other gradient update are worse in the last third
  of the streams than in the first third (`continual_<ds>_summary.json`).
- rdumb, roid and rmt lose less accuracy from the first to the last third
  than tent and eata.
- (b) Held out: the final method's harm stays <= 10 % on CIFAR-10-C and
  CIFAR-100-C.
- The final method's harm in (a) is at most 3 points above its harm in (c).

## Records (not changes)

(Recorded after the build: data checksums, f0 accuracy, the summary file per
dataset, build time and GPUs.)

CIFAR-10-C (`continual_cifar10_summary.json`): 80 streams, 1200 worlds, mean
f0 accuracy 0.598 (sanity range [0.35, 0.85]). Accuracy over the stream,
first / last third: tent 0.730 / 0.735, tent_hi 0.221 / 0.111, pl 0.597 /
0.362, eata 0.693 / 0.695, sar 0.659 / 0.646, deyo 0.696 / 0.631, cotta
0.741 / 0.753, rdumb 0.700 / 0.698, roid 0.638 / 0.593, rmt 0.731 / 0.745.

ImageNet-C (`continual_imagenet_summary.json`): 40 streams, 600 worlds, mean
f0 accuracy 0.293 (sanity range [0.12, 0.50]). Built on V100 (gpuvolta), 8
shards of 5 streams. Rule evaluations not run (see the change log).

CIFAR-10-C rule evaluation: jobs 187236928 (split cache and pair_point,
stopped by the disk quota in the pair_point M = 2 stage) and 187311600
(73_rules_only.pbs, 27 min, 21 workers). Split cache 229 GB. Harm % / gain
in points of accuracy per test domain, alpha = 0.1:

| split | self-tuned | safe mode (H=3, m=3) | CAG-blend | best external (harm <= 12 %) | oracle single |
|---|---|---|---|---|---|
| (a) N = 150 (20 splits) | 1.5 / 18.59 | 1.1 / 13.30 | 7.4 / 15.36 | learned selector (LTT) 6.0 / 15.16 | 0.0 / 16.98 |
| (a) N = 60 (20 splits) | 2.0 / 18.28 | 1.3 / 11.95 | 4.5 / 15.17 | | 0.0 / 17.03 |
| (b) held out (30 splits) | 1.5 / 18.61 | 1.4 / 14.72 | 4.7 / 15.43 | | 0.0 / 17.00 |

Per split at N = 150 (rules_review_stats): CAG-Nest harm 1.5 % (95 % CI
1.4-1.7), no split above alpha; CAG-blend 7.4 % (5.9-9.6), 1 of 20 splits
above alpha. Always best-on-calibration: 22.7 % / 13.11 at N = 150, 17.4 % /
15.05 held out.

Criteria (CIFAR-10-C only; ImageNet-C not evaluated):
1. (a) N = 150: harm 1.5 % <= 10 % and gain 18.59 >= CAG-blend 15.36 - 0.1.
   Met on CIFAR-10-C; not evaluated on ImageNet-C.
2. (a) N = 60: harm 2.0 % <= 10 %. Met on CIFAR-10-C; not evaluated on
   ImageNet-C.
3. Not evaluated (asks for both datasets). On CIFAR-10-C alone, 18.59 is
   above the best external label-free method with harm <= 12 % (learned
   selector, LTT, 15.16).

Predictions:
- tent_hi and at least one other gradient update worse in the last third:
  true (tent_hi 0.221 -> 0.111, pl 0.597 -> 0.362, deyo 0.696 -> 0.631).
- rdumb, roid and rmt lose less than tent and eata: false. tent and eata do
  not lose (+0.5 and +0.2 points); rmt gains 1.4, rdumb loses 0.1, roid 4.6.
- (b) harm <= 10 % on CIFAR-10-C: true (1.5 %); CIFAR-100-C dropped.
- (a) harm at most 3 points above (c): not evaluated ((c) not run).

## Change log

- 2026-12-18, before any data was downloaded or any world built: CIFAR-100-C
  dropped. Its ResNet-26 checkpoint is not available on the cluster that runs
  this experiment, and a newly trained one would differ from the f0 of the
  episodic CIFAR-100-C results. Criteria 1 and 2 now apply to CIFAR-10-C and
  ImageNet-C; criterion 3, which asked for two of three datasets, now asks for
  both remaining datasets.
- 2026-12-21, after both world sets were built and before any rule
  evaluation of either dataset had finished (no harm or gain of any continual
  split had been seen): the rule evaluations of ImageNet-C, (a) and (b), and
  the comparison (c) on both datasets are not run, for compute and time. A
  first ImageNet-C run stopped when the shared disk quota was full, and its
  partial cache was deleted. The ImageNet-C worlds stay as built (600 worlds,
  mean f0 0.293). Only CIFAR-10-C (a) and (b) are evaluated. Criteria 1 and 2
  are checked on CIFAR-10-C only; criterion 3, which asks for both datasets,
  cannot be decided and is reported as not evaluated.
- 2026-12-21, same day, before any rule output of continual CIFAR-10-C
  existed: the pair_point variants M = 2, 5, 20, 50 (used only by the M rows
  of rules_sens.py; no criterion uses them) are not computed, because they
  would need about 120 GB more of the shared disk quota. The rule evaluations,
  rules_review, rules_review_stats and world_baselines run on the complete
  split cache with the default M = 10 (scripts/nci/73_rules_only.pbs).
