# Protocol: CIFAR-10-C single-image streams (registered 2026-12-17, before any world is built)

## Question

Does CAG-Nest stay safe and useful when the updates see one test image at a
time, where updates that rely on batch statistics are known to fail?

## Model and worlds

- f0: the CIFAR-10 ResNet-20 of the main CIFAR-10-C experiments
  (`data/weights/cifar10_resnet20-4118986f.pt`).
- `experiments/cifar10c_modern.py` with B1=1 MENU_SET=all10 RICH=1:
  15 corruptions x 5 severities x {uniform, skewed (Dirichlet 0.4)} class
  prior x 2 independent draws = 300 worlds of 1,000 images, seeds fixed by the
  world key.
- Batch size 1: every update adapts on and predicts one new image. A layer that
  uses batch statistics cannot normalise a single image, so, as `tta_modern.run`
  does for any batch of one, the previous image of the stream is added to the
  batch (its prediction is not counted again). LAME's neighbour graph and
  T3A's prototypes are updated in the same way.
- Menu: bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta. Learning
  rates: those of the batch-16 CIFAR experiments (`tm.LR`, CoTTA Adam 1e-3)
  divided by 16 (linear scaling). Not tuned.

## Evaluation

`scripts/run_rules.sh cifar10c_b1 cifar10c_b1_all10_rich_worlds.pkl <menu>
noshift` with NS = 20,64,160, REPS = 20, HELDOUT_REPS = 2, alpha = 0.1, then
`rules_review.py` and `world_baselines.py`. Held out: one corruption type is
the test set. The batch-size and severity shift scenarios do not apply (one
batch size), hence noshift.

Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode
(H = 3, m = 3) optional.

## Criteria

1. Held out: the final method has harm <= 10 % and gain >= CAG-blend - 0.1.
2. Seen N = 64 and N = 160: the final method has harm <= 10 %.
3. Held out: the final method's gain is at least that of the best external
   label-free method with harm <= 12 %.

## Predictions (not criteria)

- "bn" and the entropy-based updates using batch statistics harm a majority of
  the worlds at batch size 1.
- The final method deploys these updates on few points and gains less than at
  batch size 16.
- Held out, the final method gains more than the best single update chosen
  with test labels.

## Records (not changes)

(Recorded after the build step: number of worlds, f0 accuracy, run time.)

- 2026-12-19 22:23, build jobs 187118296 and 187118297 (one V100 each, 8 shard
  processes each; 6 h 14 min and 6 h 03 min): 300 worlds of 1,000 images; f0
  accuracy on the uniform worlds 0.682. An earlier build attempt on 2026-12-18
  stopped because the data directory was not found; the build was repeated
  after the data path was linked.
- Share of the 300 worlds on which each update lowers accuracy (mean change in
  points): bn 86.7 % (-19.9), tent 85.3 % (-18.5), tent_hi 94.3 % (-36.8),
  pl 88.0 % (-20.0), eata 86.7 % (-19.7), sar 86.7 % (-19.5), deyo 88.0 % (-20.4),
  lame 57.7 % (-0.2), t3a 42.3 % (+0.2), cotta 83.3 % (-16.7).
- 2026-12-20 00:40, rules job 187118298 (48 cores, 2 h 17 min). Held out
  (30 splits): self-tuned CAG-Nest harm 7.2 % / gain 5.60 points, deploying on
  every test world; CAG-blend 5.2 / 1.59; best external label-free method with
  harm <= 12 %: learned selector, conformal, 5.7 / 1.10; always the update best
  on calibration 51.7 / -0.25; best single update chosen with test labels 3.24.
  Seen (20 splits): N = 20 4.4 / 0.48, N = 64 4.5 / 1.93, N = 160 6.2 / 5.28.
  Safe mode (H = 3, m = 3), held out: 6.8 / 4.80.
- Criteria: 1 met (harm 7.2 <= 10, gain 5.60 >= 1.59 - 0.1); 2 met (4.5 and 6.2);
  3 met (5.60 >= 1.10).
- Predictions: bn and the entropy-based updates harm a majority of the worlds:
  true (83-94 %); the final method gains less than at batch size 16: true (5.60
  against 9.62 held out on the batch-16 CIFAR-10-C worlds with the same menu,
  `rules_local_cifarmodern.txt`); it deploys on few points: not measured by these
  outputs, which count deployment per world (100 %); held out, it gains more than
  the best single update chosen with test labels: true (5.60 against 3.24).

## Change log

(empty)
