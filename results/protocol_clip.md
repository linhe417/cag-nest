# Protocol: zero-shot CLIP as f0 (registered 2026-12-18, before the weights are downloaded)

## Question

With a vision-language f0 (zero-shot CLIP ViT-B/16), whose errors and whose
response to TTA differ from a supervised network, does CAG-Nest stay safe on
natural shifts?

## Model

- CLIP ViT-B/16 (Radford et al., 2021), Hugging Face checkpoint
  `openai/clip-vit-base-patch16`: config.json, model.safetensors and the
  tokenizer files, loaded with transformers, `use_safetensors=True`,
  `local_files_only=True`, no remote code (SHA-256 of model.safetensors
  recorded after download).
- Classifier: text embeddings of "a photo of a {class}." (one template),
  normalised, times CLIP's logit scale, as a fixed bias-free head over the
  normalised image embedding (`experiments/clip_zeroshot.py`). Class names:
  torchvision's ImageNet category names (ImageNet-R: its 200 classes;
  ImageNet-V2: all 1000) and the DomainNet-126 folder names.
- Images are preprocessed as for the ResNet-50 worlds (shorter side 256,
  centre crop 224) and renormalised with CLIP's mean and standard deviation.

## Worlds

The worlds of `protocol_imagenetr.md`, `protocol_imagenetv2.md` and
`protocol_domainnet.md` (same keys, same images) with ARCH=clip_b16.
Menu (11): tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta, roid, rmt
("bn" is dropped: there is no BatchNorm). LayerNorm parameters of the image
tower are adapted with the ViT-B/16 learning rates of `tta_modern.py`
(LR_IMAGENET_VIT) scaled by b/64; CoTTA and RMT update all image-tower
weights. Not tuned. Rich worlds.

## Evaluation

Each dataset separately, `scripts/run_rules.sh <name> <worlds> <menu> noshift`,
alpha = 0.1, REPS = 20, then `rules_review.py`, `rules_review_stats.py` and
`world_baselines.py`:

- imagenetr_clip: NS = 20,64,160, HELDOUT_REPS = 2 (group: rendition);
- imagenetv2_clip: NS = 20,64, HELDOUT_REPS = 2 (group: test set);
- domainnet126_clip: NS = 20,64,160, HELDOUT_REPS = 4 (group: domain).

Final method: self-tuned CAG-Nest; safe mode optional.

## Sanity check (stops the experiment, not a criterion)

Mean f0 accuracy over the uniform-prior worlds: ImageNet-R within
[0.55, 0.90], ImageNet-V2 within [0.45, 0.80], DomainNet-126 within
[0.45, 0.90] (`merge` checks it).

## Criteria

1. Held out, on each dataset: the final method has harm <= 10 % and gain >=
   CAG-blend - 0.1.
2. Seen N = 64, on each dataset: the final method has harm <= 10 %.
3. Held out, on at least two of the three datasets: the final method's gain
   is at least that of the best external label-free method with harm <= 12 %.

## Predictions (not criteria)

- Updates help CLIP less than the ResNet-50 on the same worlds: the mean gain
  of the best single update is smaller on ImageNet-R and DomainNet-126.
- At least one update harms more than half of the worlds when always
  deployed.

## Records (not changes)

- 2026-12-18 05:11, download job 187089408: openai/clip-vit-base-patch16 at commit
  57c216476eefef5ab752ec549e440a49ae4ae5f3; pytorch_model.bin 598,641,023 bytes,
  SHA-256 ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0
  (size and hash checked; pickle scan: no globals outside torch and collections).
  transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0. The load check of
  `clip_zeroshot.py` passed (all weights match the config).
- (f0 accuracy per group, build time and GPUs are recorded after the build.)

- 2026-12-20, builds (exit 0): ImageNet-R on two V100 jobs and one H200 job,
  ImageNet-V2 and DomainNet-126 on H200. f0 accuracy on the uniform worlds:
  ImageNet-R 0.666 (240 worlds); ImageNet-V2 0.641 (96 worlds; matched-frequency
  0.594, threshold0.7 0.636, top-images 0.692); DomainNet-126 0.803 (144 worlds;
  clipart 0.807, painting 0.819, sketch 0.782). All three pass the sanity check.
- 2026-12-20, rules jobs (exit 0): imagenetv2_clip 187220590 (7 min),
  imagenetr_clip 187220591 (18 min), domainnet126_clip 187224299 (9 min; the
  first job 187220593 is discarded, see the change log).
- (a) Held out, self-tuned CAG-Nest harm % / gain points, then CAG-blend, the
  best external label-free method with harm <= 12 %, the best single update
  chosen with test labels, and safe mode (H = 3, m = 3):
  ImageNet-R (30 splits): 22.1 / 0.94, deploying on every test world; CAG-blend
  7.7 / 0.02; learned selector, conformal, 9.8 / 0.28; oracle 2.07; safe mode
  18.1 / 1.40. With embroidery held out the mean gain is -12.35 points; on the
  other 14 types it is +0.34 to +3.56.
  ImageNet-V2 (6 splits): 3.6 / 0.19, deploying on 20 % of the test worlds;
  CAG-blend 6.8 / 0.00; AETTA, conformal, 9.4 / -0.00; oracle 0.88; safe mode
  3.6 / 0.19.
  DomainNet-126 (12 splits): 16.0 / 0.75, deploying on 78 %; CAG-blend 5.0 /
  0.03; learned selector, conformal, 6.9 / 0.47; oracle 1.06; safe mode 15.6 /
  0.74.
  Seen N = 64 (20 splits): ImageNet-R 4.3 / 0.42, ImageNet-V2 5.3 / 0.22,
  DomainNet-126 4.6 / 0.43 (N = 20: 5.0 / 0.05, 2.9 / 0.00, 5.2 / 0.06;
  ImageNet-R N = 160: 5.5 / 2.79).
- Criteria: 1 not met (held-out harm 22.1 % on ImageNet-R and 16.0 % on
  DomainNet-126 exceed 10 %; ImageNet-V2 meets it: 3.6 <= 10, 0.19 >= 0.00 -
  0.1); 2 met (4.3, 5.3, 4.6); 3 met on all three datasets (0.94 >= 0.28,
  0.19 >= -0.00, 0.75 >= 0.47).
- Predictions: updates help CLIP less than the ResNet-50 (best single update):
  true on ImageNet-R (2.07 against 3.96), false on DomainNet-126 (1.06 against
  0.88), so false as stated; at least one update harms more than half of the
  worlds when always deployed: true on all three (rmt 97.9-100 %, CoTTA
  47.1-80.6 %, T3A 36.5-74.3 %).

## Change log

- 2026-12-18, before any CLIP world was built: the weights are the
  pytorch_model.bin of the same checkpoint, at the fixed commit above, loaded
  with `torch.load(weights_only=True)` after the size, hash and pickle checks,
  instead of model.safetensors with `use_safetensors=True`. Model, config,
  tokenizer, classifier, worlds, menu, criteria and predictions are unchanged.
- 2026-12-20, after the build and before any rule result was read:
  domainnet126_clip has 144 worlds (the DomainNet-126 worlds of
  `protocol_domainnet.md`, whose stated count of 288 is an arithmetic error;
  see its change log). A seen split with N = 160 leaves no test world, so the
  first rules job stopped with an error and was discarded; domainnet126_clip
  uses N = 20 and 64. Criteria and predictions use only held-out splits and
  N = 64, so they are unchanged.
