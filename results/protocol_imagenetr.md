# Protocol: ImageNet-R, natural rendition shift (registered 2026-12-17, before any data is downloaded)

## Question

Does CAG-Nest stay safe and useful when the shift is natural (renditions such
as art, cartoons, sketches or toys instead of synthetic corruptions), (a) when
the labelled domains are other rendition types and (b) when they are synthetic
ImageNet-C corruptions only?

## Data and source model

- ImageNet-R (`imagenet-r.tar`, 2,191,079,936 bytes, from the authors' page
  people.eecs.berkeley.edu/~hendrycks/), 30,000 images of 200 ImageNet
  classes. The rendition type is the prefix of each file name.
- f0: the torchvision ResNet-50 IMAGENET1K_V1 weights (SHA-256 prefix
  0676ba61, `weights_only=True`) used for ImageNet-C, without training. Its
  classifier is restricted to the 200 ImageNet-R classes (the rows of the
  1000-way head at those classes, the standard ImageNet-R evaluation). The map
  from wnid to class index is the sorted list of the 1000 ImageNet wnids, taken
  from the wnid lists in the authors' evaluation script (read as text, not run).
- Preprocessing: shorter side resized to 256, centre crop 224, ImageNet mean
  and standard deviation.
- `experiments/imagenetr_build.py`; the world list is
  `results/imagenetr_index.json` (deterministic, from the archive listing).

## Worlds

- For each rendition type with at least M = 250 images: K = 4 draws x
  {uniform, skewed class prior (Dirichlet 0.4)} x batch {16, 128}, i.e. 16
  worlds per type, M images each, drawn with a seed fixed by the world key as
  in `imagenetc_build.py`. Rendition types with fewer than M images are
  excluded and listed under Records. Group: the rendition type.
- Menu: bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta with the
  ImageNet learning rates of `tta_modern.py` (LR_IMAGENET) scaled by b/64, as
  for ImageNet-C; not tuned. Rich worlds (accuracy proxies stored).

## Evaluation

(a) Main: `scripts/run_rules.sh imagenetr_10 imagenetr_all10_rich_worlds.pkl
<menu> noshift` with NS = 20,64,160, REPS = 20, HELDOUT_REPS = 2,
alpha = 0.1, then `rules_review.py` and `world_baselines.py`.

- Held out: one rendition type is the test set; the other types give the
  reference and calibration domains.
- Seen: N labelled worlds drawn from all types, the rest are test worlds.

(b) Transfer: `imagenetr_build.py transfer` joins the 300 ImageNet-C
ResNet-50 worlds (ten-method rich menu) and the ImageNet-R worlds as one group
"imagenet_r". `run_rules.sh imagenetr_transfer imagenetr_transfer_worlds.pkl
<menu> noshift` with SPLITS = heldout, HELDOUT_GROUPS = imagenet_r,
HELDOUT_REPS = 5: reference and calibration domains are ImageNet-C worlds
only, test worlds are all ImageNet-R worlds.

Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode
(H = 3, m = 3) optional.

## Sanity check (stops the experiment, not a criterion)

f0 accuracy, averaged over the uniform-prior worlds, must be between 25 %
and 50 %
(published ResNet-50 accuracy is about 36 %). Outside this range the class
mapping or preprocessing is wrong; it is fixed and the fix is recorded in the
change log before any rule is evaluated.

## Criteria

1. (a) Held out: the final method has harm <= 10 % and gain >= CAG-blend - 0.1.
2. (a) Seen N = 64 and N = 160: the final method has harm <= 10 %.
3. (a) Held out: the final method's gain is at least that of the best external
   label-free method with harm <= 12 %.
4. (b) Transfer: the final method has harm <= 10 %.

## Predictions (not criteria)

- Always adapting harms at least 30 % of the worlds for at least one update.
- Gains are smaller than on ImageNet-C.
- (a) Held out, the final method gains more than the best single update chosen
  with test labels.
- (b) Transfer is the hardest case: the final method keeps harm <= 10 % but
  gains less than in (a), or abstains on most worlds.

## Records (not changes)

- 2026-12-17 20:31, download job 187073290: archive 2,191,079,936 bytes, SHA-256
  18c6bf493b39a0d975d48e587437f562caab9c52ae6327dcfa9dd8eb54aa1b52; 30,202
  archive entries, 30,000 images, 200 classes, 1,000 wnids read from the
  evaluation script.
- Rendition types (images): misc 5673, sketch 4634, cartoon 3726, painting 2835,
  deviantart 2163, tattoo 1947, art 1528, toy 1511, videogame 1422, sculpture
  1196, graffiti 941, embroidery 722, graphic 644, origami 550, sticker 508.
  All 15 have at least M = 250 images, so none is excluded: 240 worlds. "misc"
  is the archive's own label for renditions outside the other types; it is
  kept as one group, as registered.
- (f0 accuracy is recorded after the build step.)

- 2026-12-18 09:51, build: 240 worlds; f0 accuracy on the uniform worlds: {"n_worlds": 240, "f0_accuracy_uniform": 0.33279999999999993}.

- 2026-12-19 01:39, rules job 187126085 (24 cores, 7 h 58 min; the continuation job
  187143442 found the run complete and exited). (a) Held out (30 splits):
  self-tuned CAG-Nest harm 5.0 % / gain 4.53 points; CAG-blend 1.5 / 1.44; best
  external label-free method with harm <= 12 %: learned selector, conformal,
  6.9 / 2.42; best single update chosen with test labels: 3.96. Seen (20 splits):
  N = 20 4.0 / 1.01, N = 64 5.2 / 3.77, N = 160 1.8 / 5.78. (b) Transfer (5 splits):
  29.5 / 2.07, deploying on every test world; CAG-blend 37.1 / 1.38; always the
  update best on calibration 35.0 / 1.54; safe mode (H = 3, m = 3) abstains on
  every test world (0.0 / 0.00).
- Criteria: 1 met (harm 5.0 <= 10, gain 4.53 >= 1.44 - 0.1); 2 met (5.2 and 1.8);
  3 met (4.53 >= 2.42); 4 not met (harm 29.5 > 10).
- Predictions: always adapting harms at least 30 % of the worlds for at least one
  update: true (each update lowers accuracy on 29-74 % of the worlds, T3A 74 %);
  gains smaller than on ImageNet-C: true (4.53 against 16.86); held out, the final
  method gains more than the best single update chosen with test labels: true
  (4.53 against 3.96); (b) harm <= 10 % with a smaller gain, or abstention on most
  worlds: false for the final method (harm 29.5 %, deploys everywhere); safe mode
  abstains on all worlds.

## Change log

(empty)
