# Protocol: ImageNet-V2, mild natural shift (registered 2026-12-17, before any data is downloaded)

## Question

When the shift is mild and natural (a new test set collected the way the
ImageNet validation set was), where an update is often not needed, does
CAG-Nest stay safe, (a) when the labelled domains are other ImageNet-V2 test
sets and (b) when they are synthetic ImageNet-C corruptions only?

## Data and source model

- ImageNet-V2, the three archives of the Hugging Face dataset
  vaishaal/ImageNetV2 (MIT licence), each 10,000 images, 10 per class:
  - `imagenetv2-matched-frequency.tar.gz`, 1,264,079,360 bytes, SHA-256
    f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c;
  - `imagenetv2-threshold0.7.tar.gz`, 1,249,906,176 bytes, SHA-256
    32142bfe998f9cfa4141be691f6a80eeb1e27b24bd532a668eb08c26d98897a2;
  - `imagenetv2-top-images.tar.gz`, 1,245,927,936 bytes, SHA-256
    85e4ace30f3f0d660152062254b8759dda66267b27f7ec0fd8d5768f1073a04b.
  (Sizes and SHA-256 as listed by the hosting service before download.)
  The class of an image is its folder name, the index in the sorted list of
  the 1000 ImageNet wnids (the torchvision class order).
- f0: the torchvision ResNet-50 IMAGENET1K_V1 weights (SHA-256 prefix
  0676ba61, `weights_only=True`) used for ImageNet-C and ImageNet-R, without
  training, with its 1000-way classifier.
- Preprocessing: shorter side resized to 256, centre crop 224, ImageNet mean
  and standard deviation (as for ImageNet-R).
- `experiments/imagenetv2_build.py`; the world list is
  `results/imagenetv2_index.json` (deterministic, from the archive listings).

## Worlds

- For each of the three test sets: K = 8 draws x {uniform, skewed class prior
  (Dirichlet 0.4)} x batch {16, 128}, i.e. 32 worlds per test set and 96 in
  all, M = 250 images each, drawn with a seed fixed by the world key as in
  `imagenetr_build.py`. Group: the test set.
- Menu: bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta with the
  ImageNet learning rates of `tta_modern.py` (LR_IMAGENET) scaled by b/64, as
  for ImageNet-C and ImageNet-R; not tuned. Rich worlds.

## Evaluation

(a) Main: `scripts/run_rules.sh imagenetv2_10 imagenetv2_all10_rich_worlds.pkl
<menu> noshift` with NS = 20,64 (96 worlds leave too few test worlds for
N = 160), REPS = 20, HELDOUT_REPS = 2, alpha = 0.1, then `rules_review.py`
and `world_baselines.py`.

- Held out: one test set is the test set; the other two give the reference
  and calibration domains.
- Seen: N labelled worlds drawn from all three, the rest are test worlds.

(b) Transfer: `imagenetv2_build.py transfer` joins the 300 ImageNet-C
ResNet-50 worlds (ten-method rich menu) and the ImageNet-V2 worlds as one
group "imagenet_v2". `run_rules.sh imagenetv2_transfer
imagenetv2_transfer_worlds.pkl <menu> noshift` with SPLITS = heldout,
HELDOUT_GROUPS = imagenet_v2, HELDOUT_REPS = 5: reference and calibration
domains are ImageNet-C worlds only, test worlds are all ImageNet-V2 worlds.

Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode
(H = 3, m = 3) optional.

## Sanity check (stops the experiment, not a criterion)

f0 accuracy, averaged over the uniform-prior worlds of the three test sets,
must be between 55 % and 85 % (published ResNet-50 accuracies are roughly
63 %, 72 % and 77 % for matched-frequency, threshold0.7 and top-images).
Outside this range the class mapping or preprocessing is wrong; it is fixed
and the fix is recorded in the change log before any rule is evaluated.

## Criteria

1. (a) Held out: the final method has harm <= 10 % and gain >= CAG-blend - 0.1.
2. (a) Seen N = 64: the final method has harm <= 10 %.
3. (a) Held out: the final method's gain is at least that of the best external
   label-free method with harm <= 12 %.
4. (b) Transfer: the final method has harm <= 10 %.

## Predictions (not criteria)

- Always adapting harms at least 30 % of the worlds for at least one update,
  more often at batch 16 than at batch 128.
- Gains of every rule are small (below 2 points) because f0 is already close
  to its in-distribution accuracy.
- (b) Transfer: the final method deploys an update on few points and its gain
  is within one point of zero.

## Records (not changes)

(Recorded after the download and build steps: SHA-256 of the archives, image
counts per test set, f0 accuracy per test set.)

- 2026-12-18 01:20, download: the three archives match the registered sizes and SHA-256 (fetched in ranges from the Hugging Face address or its mirror hf-mirror.com). Index: {"n_images": 30000, "n_skipped_entries": 0, "variants": {"matched-frequency": {"images": 10000, "classes": 1000, "min_per_class": 10, "max_per_class": 10}, "threshold0.7": {"images": 10000, "classes": 1000, "min_per_class": 10, "max_per_class": 10}, "top-images": {"images": 10000, "classes": 1000, "min_per_class": 10, "max_per_class": 10}}, "M": 250, "K": 8, "n_worlds": 96}.

- 2026-12-18 09:51, build: 96 worlds; f0 accuracy on the uniform worlds: {"n_worlds": 96, "f0_accuracy_uniform": 0.7068333333333333, "by_variant": {"matched-frequency": 0.636, "threshold0.7": 0.7092499999999999, "top-images": 0.77525}}.

- 2026-12-19 00:52, rules job 187126086 (24 cores, 7 h 09 min; the continuation job
  187144234 found the run complete and exited). (a) Held out (6 splits):
  self-tuned CAG-Nest harm 3.6 % / gain 0.14 points; CAG-blend 5.7 / 0.00; best
  external label-free method with harm <= 12 %: Dis2 finite critic, LTT,
  5.2 / 0.02; best single update chosen with test labels: 0.65. Seen (20 splits):
  N = 20 5.1 / 0.02, N = 64 2.8 / 0.23. (b) Transfer (5 splits): 69.2 / -0.66,
  deploying on every test world; CAG-blend 72.1 / -1.05; always the update best on
  calibration 76.0 / -1.24; safe mode (H = 3, m = 3) abstains on every test world
  (0.0 / 0.00).
- Criteria: 1 met (harm 3.6 <= 10, gain 0.14 >= 0.00 - 0.1); 2 met (2.8);
  3 met (0.14 >= 0.02); 4 not met (harm 69.2 > 10).
- Predictions: always adapting harms at least 30 % of the worlds for at least one
  update, more often at batch 16: true for eight of ten updates (BN, Tent,
  Tent-hi, PL, EATA, SAR, DeYO lower accuracy on 90 % of the batch-16 worlds and
  52-54 % of the batch-128 worlds; CoTTA 88 % / 35 %), not for LAME (27 % / 46 %)
  and T3A (4 % / 6 %); gains of every rule below 2 points: true (largest 0.23,
  oracle 0.65); (b) the final method deploys an update on few points and its gain
  is within one point of zero: the gain (-0.66) is, but it deploys an update on
  every test world, so the first half is false.

## Change log

(empty)
