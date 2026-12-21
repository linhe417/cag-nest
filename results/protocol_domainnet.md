# Protocol: DomainNet-126, natural multi-domain shift (registered 2026-12-18, before any data is downloaded)

## Question

On a natural domain shift used by recent TTA work (real photos to clipart,
paintings and sketches, 126 classes), with two newer updates (ROID, RMT) in
the menu, does CAG-Nest stay safe and keep its gain over the label-free
baselines, also when the test domain was never labelled?

## Data and source model

- DomainNet (Peng et al., 2019), archives of the M3SDA site:
  - `http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip`, 1,270,909,081 bytes;
  - `http://csr.bu.edu/ftp/visda/2019/multi-source/painting.zip`, 3,682,180,186 bytes;
  - `http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip`, 6,062,039,589 bytes;
  - `http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip`, 2,633,992,926 bytes
  (sizes as reported by the server before download; SHA-256 recorded after
  download).
- The 126-class subset: the four `<domain>_list.txt` files of the AdaContrast
  repository (`datasets/domainnet-126/`), text only; lines
  "<domain>/<class>/<file>.jpg <label>". Images are read from the archives.
- f0: torchvision ResNet-50 IMAGENET1K_V1 (SHA-256 prefix 0676ba61) with a new
  126-way head, fine-tuned on 90 % of real (the other 10 %, fixed by a hash of
  the path, is the validation set): 10 epochs, SGD momentum 0.9, learning rate
  0.01 head / 0.001 rest, cosine schedule, weight decay 5e-4, batch 64,
  random resized crop (scale 0.25-1) and flip, mixed precision.
- Preprocessing of world images: shorter side 256, centre crop 224, ImageNet
  mean and standard deviation.
- `experiments/domainnet_build.py`.

## Worlds

- Target domains clipart, painting, sketch: K = 12 draws x {uniform, skewed
  class prior (Dirichlet 0.4)} x batch {16, 64}, M = 500 images each, seed
  fixed by the world key: 96 worlds per domain, 288 in all. Group: the domain.
- Menu (12): bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta, roid,
  rmt with the ImageNet learning rates of `tta_modern.py` scaled by b/64; not
  tuned. Rich worlds.

## Evaluation

`scripts/run_rules.sh domainnet126 domainnet126_rich_worlds.pkl <menu> noshift`
with NS = 20,64,160, REPS = 20, HELDOUT_REPS = 4, alpha = 0.1, then
`rules_review.py`, `rules_review_stats.py` and `world_baselines.py`.
Held out: one domain is the test group, the other two give the reference and
calibration domains. Final method: self-tuned CAG-Nest; safe mode optional.

## Sanity checks (stop the experiment, not criteria)

- After training, real validation accuracy >= 0.70 (`train` checks it).
- Mean f0 accuracy over the uniform-prior worlds within [0.30, 0.80]
  (published source-only ResNet-50 accuracies are roughly 0.45-0.65 per
  domain).

## Criteria

1. Held out: the final method has harm <= 10 % and gain >= CAG-blend - 0.1.
2. Seen N = 64: the final method has harm <= 10 %.
3. Held out: the final method's gain is at least that of the best external
   label-free method with harm <= 12 %.

## Predictions (not criteria)

- Always deploying the update best on the labelled domains harms at least
  20 % of the held-out worlds.
- roid or rmt is among the three updates the final method deploys most often.
- Sketch has the largest gains of the final method.

## Records (not changes)

(SHA-256 of the archives and lists, image counts, real validation accuracy,
f0 accuracy per domain, build time and GPUs.)

- 2026-12-18, training job dn_train: real validation accuracy 0.906 after 10 epochs
  (62,637 training and 6,985 validation images).
- 2026-12-20, build (dn_r50 on H200, exit 0): 144 worlds, 48 per target domain;
  f0 accuracy on the uniform worlds 0.545 (clipart 0.556, painting 0.612, sketch
  0.468). Both sanity checks pass. Archive hashes are in the download job log on
  NCI and were not copied here.
- 2026-12-20, rules job 187224298 (24 min, exit 0; the first job 187220592
  is discarded, see the change log). (a) Held out (12 splits, 3 domains x 4):
  self-tuned CAG-Nest harm 5.7 % / gain 1.76 points, deploying on every test
  world; CAG-blend 6.9 / 0.13; best external label-free method with harm <= 12 %:
  learned selector, conformal, 3.6 / 0.20; always the update best on calibration
  51.7 / 0.06; best single update chosen with test labels 0.88; safe mode (H = 3,
  m = 3) 4.7 / 1.21. Seen (20 splits): N = 20 4.1 / 0.07, N = 64 1.4 / 1.90.
- Criteria: 1 met (harm 5.7 <= 10, gain 1.76 >= 0.13 - 0.1); 2 met (1.4);
  3 met (1.76 >= 0.20).
- Predictions: always deploying the update best on the labelled domains harms
  at least 20 %: true (51.7 %); roid or rmt among the three updates deployed most
  often: not measured (the saved outputs do not record which update is
  deployed); sketch has the largest gains: true (held-out gain 2.44 on sketch,
  1.59 on clipart, 1.26 on painting).
- Always deployed on all 144 worlds, every update except LAME and T3A lowers
  accuracy on 84-99 % of the worlds (rmt 99.3 %, mean -9.6 points); LAME 52.1 %,
  T3A 31.9 %.

## Change log

- 2026-12-20, after the build and before any rule result was read: the world
  count in "Worlds" is an arithmetic error. K = 12 draws x 2 class priors x
  2 batch sizes give 48 worlds per domain, 144 in all (not 96 and 288); the
  build made exactly these 144 worlds, with K, M, priors, batch sizes and seeds
  as registered. A seen split with N = 160 labelled domains leaves no test
  world, so the first rules job stopped with an error and was discarded; the
  seen splits use N = 20 and 64. Criteria and predictions use only held-out
  splits and N = 64, so they are unchanged.
