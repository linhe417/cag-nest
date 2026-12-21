# Protocol: ImageNet-C with ViT-B/16 (registered 2026-12-15, before any ViT world is built)

## Model and menu

- Source model f0: torchvision `vit_b_16`, weights `IMAGENET1K_V1`, loaded into
  `experiments/vit_imagenet.py` with `weights_only=True` and `strict=True`.
- Menu (nine updates): tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta.
  "bn" is dropped: the network has no BatchNorm, so it would return f0.
- Gradient-based updates adapt the affine LayerNorm parameters with SGD
  (momentum 0.9) at 0.001 per batch of 64 (tent_hi 0.01), scaled linearly
  with the batch size, as in the SAR and DeYO papers for ViT-B/16. CoTTA
  updates all weights with SGD at 0.00025 per batch of 64 (no published
  ViT-B/16 setting). LAME and T3A use the penultimate features (input of
  `heads.head`). AETTA dropout sits on the outputs of encoder blocks 3, 6, 9
  and 12.
- These settings are fixed in `experiments/tta_modern.py`
  (`LR_IMAGENET_VIT`) and are not tuned on ImageNet-C.

## Worlds

`ARCH=vit_b16 MENU_SET=all10 WORLD_SIZE=5000 RICH=1 python experiments/imagenetc_build.py`:
15 corruptions x 5 severities x {uniform, Dirichlet(0.4)} x batch {16, 128},
5000 images per world, the same images per world as the ResNet-50 cache
(the sampling seed depends only on the world key). Output
`results/imagenetc_vit_all10_rich_worlds.pkl`; evaluation name `imagenetc_vit_10`.

## Evaluation

The unchanged pipeline of `scripts/run_rules.sh` (standard mode), alpha = 0.1.
Final method: self-tuned CAG-Nest (`rules_local`, "self-tuned"); safe mode:
kernel mass gate H = 3, m = 3 (optional).

## Criteria

1. Seen N = 64 and N = 160, and held-out corruption types: the final method
   has harm <= 10 % and gain >= CAG-blend - 0.1.
2. Seen N = 160 and held out: the final method's gain is at least that of the
   best external method with harm <= 12 %.
3. Shift scenarios batch 16 -> 128 and severity low -> high: the final method
   has harm <= 10 %. Safe mode has harm <= 10 % under prior uniform -> skewed
   and both batch shifts.

## Predictions (not criteria)

- Always adapting harms at least 30 % of the worlds for at least one update.
- Gains are smaller than with ResNet-50 (ViT-B/16 is more robust to the
  corruptions, so there is less to gain).
- On held-out corruption types the final method gains more than the best
  single update chosen with test labels, as on the ResNet benchmarks.
- At N = 160 the final method is at least 1 point above the best external
  method.

## Records (not changes)

- Model check 2026-12-16 10:51:46: max |logit difference| to torchvision vit_b_16 on 8 ImageNet-C images = 0.00e+00; f0 accuracy on 2000 images of gaussian_noise severity 1 = 0.7615; weights sha256 c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9.

- Checkpointing 2026-12-16 15:40:44: imagenetc_build.py now saves the shard after every world (was every 10 worlds, shards have 5). No computation changed.
- Smoke test 2026-12-16 15:45:47: 5879 s per world (including model loading and other jobs on the same GPU).

| world | f0 | tent | tent_hi | pl | eata | sar | deyo | lame | t3a | cotta |
|---|---|---|---|---|---|---|---|---|---|---|
| gaussian_noise s1 uniform b16 | 0.754 | +0.003 | +0.012 | +0.000 | +0.009 | +0.001 | +0.007 | +0.000 | +0.000 | +0.006 |
| motion_blur s1 uniform b16 | 0.737 | +0.007 | +0.022 | +0.001 | +0.017 | +0.006 | +0.023 | -0.002 | +0.001 | +0.015 |
| brightness s1 uniform b16 | 0.788 | +0.002 | +0.008 | -0.001 | +0.003 | +0.001 | +0.004 | +0.001 | +0.001 | +0.008 |
- Full package 2026-12-17: 300 worlds (20 per corruption type, 5,000 images each),
  md5 2f2e76a5879f8506a0e1b222b2811d96; the 280 worlds of the earlier 56-shard
  package are identical, the other 20 are those of shards 27, 28, 30 and 32.
- Execution on NCI Gadi 2026-12-17: the 140 splits of the standard run are built
  by three parallel jobs (seen, held-out, shift; `scripts/nci/11_vit_part.pbs`)
  with the same scripts and settings as `run_rules.sh` in standard mode, after a
  timing job on the first held-out split; `run_rules.sh` then finds every split
  built and runs the rule scripts. Split keys, seeds and outputs are those of a
  single `run_rules.sh` call.
- 2026-12-18 01:24, NCI job 187078125 (after the three cache jobs 187078122-24):
  evaluation of the 300 worlds with the unchanged pipeline, 140 splits
  (seen 80, held out 30, shift 30). Final method (self-tuned), harm % / gain:
  held out 0.0 / 6.97, seen N = 64 0.1 / 6.67, N = 160 0.0 / 6.98; CAG-blend
  10.0 / 3.59, 6.4 / 4.55, 5.4 / 4.89; oracle single 6.39 (held out).
  Best external method with harm <= 12 %: learned selector plug-in, 2.0 / 6.08
  (held out) and 1.7 / 6.08 (N = 160).
  Shifts: batch 16 -> 128 0.0 / 6.46, severity low -> high 0.5 / 10.20; safe
  mode (H = 3, m = 3) harm 0.0 under prior uniform -> skewed and both batch
  shifts (it deploys on 0-2 % of the points there).
  Criteria 1-3: met. Predictions: always adapting harms at least 30 % of the
  worlds for some update (lame 67.7 %, t3a 45.7 %): true; gains smaller than
  with ResNet-50 (held out 6.97 against 16.9): true; held out above the best
  single update chosen with labels (6.97 > 6.39): true; at N = 160 at least
  1 point above the best external method: false (0.90 points).

## Change log

(empty)
