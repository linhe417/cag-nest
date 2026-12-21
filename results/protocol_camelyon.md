# Protocol: Camelyon17-WILDS, natural shift across hospitals (registered 2026-12-17, before any image is downloaded)

## Question

Does CAG-Nest stay safe and useful in a medical deployment where the shift is
a new hospital (staining, scanner, patients) and the labelled domains are
slides from other hospitals?

## Data and source model

- Camelyon17-WILDS v1.0 (`camelyon17_v1.0.tar.gz`, CodaLab bundle
  0xe45e15f39fb54e9d9e919556af67aabe, 10,689,556,767 bytes): 455,954 patches
  of 96 x 96 from 50 slides, 10 per hospital (centers 0-4), labelled tumour /
  normal. Only `metadata.csv` was read before registration (patch counts per
  hospital, slide and split; no image).
- Held-out slides: in each training hospital (0, 3, 4), the two slides with the
  smallest crc32("slide<id>").
- f0: ResNet-50 initialised from the torchvision IMAGENET1K_V1 weights (SHA-256
  prefix 0676ba61, `weights_only=True`), last layer replaced by 2 outputs,
  trained on the WILDS training patches (split 0) of hospitals 0, 3 and 4
  without the held-out slides: SGD 1e-3, momentum 0.9, weight decay 1e-2,
  batch 32, 5 epochs, no augmentation, mixed precision (the WILDS ERM recipe,
  with an ImageNet ResNet-50 instead of a DenseNet-121 from scratch). No early
  stopping, no tuning.
- `experiments/camelyon_build.py`; world list `results/camelyon_index.json`
  (deterministic, from metadata.csv).

## Worlds

- Pool: all patches of the 6 held-out slides and of the 20 slides of
  hospitals 1 and 2; none was used to train f0.
- Patches of a slide shuffled with a seed fixed by the slide, cut into worlds
  of M = 250 patches, at most 10 per slide; batch size 16 or 64, alternating.
  Group: the hospital.
- Menu: bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta with the
  ImageNet learning rates of `tta_modern.py` scaled by b / 64, not tuned. Rich
  worlds.

## Evaluation

`scripts/run_rules.sh camelyon_10 camelyon_rich_worlds.pkl <menu> noshift`
with NS = 20,64,160, REPS = 20, HELDOUT_REPS = 4 (five hospitals), alpha = 0.1,
then `rules_review.py` and `world_baselines.py`.

- Held out: one hospital is the test set; the other hospitals give the
  reference and calibration domains.
- Seen: N labelled worlds drawn from all hospitals, the rest are test worlds.

Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode
(H = 3, m = 3) optional.

## Sanity check (stops the experiment, not a criterion)

f0 accuracy on 5,000 in-distribution validation patches (split 1 of the
training slides) must be at least 85 %; below it the training or the data
loading is wrong, and the fix is recorded in the change log before any world
is built. The accuracy on the new hospitals is recorded, not checked.

## Criteria

1. Held out: the final method has harm <= 10 % and gain >= CAG-blend - 0.1.
2. Seen N = 64 and N = 160: the final method has harm <= 10 %.
3. Held out: the final method's gain is at least that of the best external
   label-free method with harm <= 12 %.

## Predictions (not criteria)

- f0 accuracy varies strongly between hospitals; it is lowest on a hospital
  never used for training.
- Always adapting harms at least 30 % of the worlds for at least one update.
- Held out, the final method gains more than the best single update chosen
  with test labels.

## Records (not changes)

(Recorded after the download, training and build steps: archive checksum,
number of worlds per hospital, f0 accuracy.)

## Change log

(empty)
