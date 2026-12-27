# CAG-Nest: calibrated point-wise gains from the flip set

Code for the paper

> Linhe Zheng, Zhuolin Zhong, Ziyan Chen, Yanjun Li.
> **When Should Models Adapt? Risk-Controlled Test-Time Adaptation for Out-of-Distribution (OOD) Generalization via Conformal Prediction.** 2026.

A deployed model `f0` and a menu of label-free updates (test-time adaptation
methods, learning rates, replacement models) are given. On each unlabelled
target batch, CAG-Nest decides whether to use an update and on which points:
an update changes predictions only on its *flip set*, where it disagrees with
`f0`. A point law learned on labelled shift domains says which flips are likely
corrections, the update is applied only to those, and a conformal step over
calibration domains bounds the probability that the deployed predictor is worse
than `f0` on a new domain by `alpha` (when calibration and deployment domains
are exchangeable).

## Install

```
pip install -r requirements.txt
```

Python 3.10 or later. The library (`cag/`) needs NumPy, SciPy and
scikit-learn; PyTorch and matplotlib are used by the experiments.

## Layout

| Path | Contents |
|---|---|
| `cag/bounds.py` | sharp bounds on the flip set under the Gamma-odds model, robustness value |
| `cag/certify.py`, `cag/conformal.py`, `cag/pattern_model.py` | whole-update certificate, conformal calibration over domains, stratified and blended reference laws |
| `experiments/pair_point.py` | label-free point features and the gradient-boosted point law |
| `experiments/rules_local.py` | CAG-Nest: gated candidates, discount, nesting, self-tuning on reference domains, optional safe mode |
| `experiments/prep_cache.py`, `experiments/prep_aux.py` | train/reference/calibration/test splits (seen, held-out, shift) and scored split caches |
| `experiments/*_build.py`, `experiments/cifar10c_modern.py`, `experiments/tta_modern.py` | world builders: run `f0` and every update on every domain and store the predictions |
| `scripts/run_rules.sh` | the whole evaluation chain on one world cache |
| `results/` | outputs reported in the paper (JSON / text) and the pre-registration protocols (`protocol_*.md`, `prereg_modern.md`) |
| `tests/` | unit tests of the bounds |

A *world* is one domain with the labels and the predictions and confidences of
`f0` and of every update on it (keys `fams, y, p0, c0, pa, ca`). All decision
rules run on CPU from these caches.

## Reproducing the paper

1. **Build worlds** (GPU for the image benchmarks):

   | Paper | Script |
   |---|---|
   | CIFAR-10-C / CIFAR-100-C, 10 methods and 9 learning rates, mixed-corruption streams | `experiments/cifar10c_modern.py` (`DATASET=cifar100`, `MENU_SET=all10` or `lr`, `WILD=1`) |
   | ImageNet-C (ResNet-50, ViT-B/16) | `experiments/imagenetc_build.py`, `experiments/vit_imagenet.py` |
   | ImageNet-R, ImageNet-V2, DomainNet-126 | `experiments/imagenetr_build.py`, `experiments/imagenetv2_build.py`, `experiments/domainnet_build.py` |
   | Zero-shot CLIP | `experiments/clip_zeroshot.py` |
   | Census income (ACS) | `experiments/acs_build.py`, `experiments/acs_replace_build.py` |
   | Single-image updates, continual streams | `experiments/cifar10c_modern.py` with `B1=1`, `experiments/continual_build.py` |

   CIFAR-10-C can be fetched with `python scripts/get_cifar10c.py`; the other
   datasets are obtained from their official sources (see each builder's
   docstring for the expected paths).

2. **Evaluate all rules** on a world cache:

   ```
   export PREP_CACHE=/path/to/cache WORKERS=32
   bash scripts/run_rules.sh imagenetc10 imagenetc10_worlds.pkl bn,tent,tent_hi,pl,eata,sar,deyo,lame,t3a,cotta
   ```

   This builds the splits (N in {20, 64, 160, 240}, held-out groups, shift
   scenarios), fits the point laws and runs CAG-Nest, its variants and safe
   mode (`rules_local.py`, `rules_v3.py`, `rules_extra.py`, `rules_support.py`,
   `rules_sens.py`) and the calibrated label-free baselines (`baselines_cached.py`,
   with scores from `label_free_baselines.py`; accuracy estimators in
   `acc_estimators.py`, Learn-then-Test calibration in `ltt.py`). Add `wild` as a
   fourth argument for streams.

3. **Further analyses**

   | Paper | Script |
   |---|---|
   | Oracles, majority vote, labelled A/B tests | `experiments/world_baselines.py` |
   | Score ablation, split-level statistics (bootstrap intervals, splits above alpha) | `experiments/rules_review.py`, `experiments/rules_review_stats.py` |
   | Point-wise baselines (confidence-difference gate, gain regression) | `experiments/pointwise_baselines.py`, `experiments/pointwise_summary.py` |
   | Stress tests (non-exchangeable calibration) | shift splits of `run_rules.sh`, `experiments/stress.py` |
   | Run time of the rules and of the update menu | `experiments/runtime_point.py`, `experiments/runtime_menu.py` |

The pre-registration protocols in `results/` record each experiment's criteria
and predictions before it was run, and a change log and the outcome after.

## Data and weights

- World caches (about 0.8 GB) are not in this repository; rebuild them with the
  scripts above.
- `data/weights/cifar10_resnet20-4118986f.pt` is redistributed from
  pytorch-cifar-models under its BSD 3-Clause licence (`data/weights/NOTICE.txt`).
  Weights are loaded with `torch.load(..., weights_only=True)`.
- The CIFAR-100 ResNet-26 used in the paper was trained separately and its
  weights are not included; pass them with `CIFAR100_WEIGHTS=... CIFAR100_DEPTH=26`.
- The census MLPs and small replacement models are in `data/weights/`; the
  random-forest replacement model (136 MB) is not, and is retrained by
  `python experiments/acs_replace_build.py train`.

Set `OMP_NUM_THREADS=1` when running several scripts in parallel.

## Citation

```
@misc{zheng2026adapt,
  author = {Zheng, Linhe and Zhong, Zhuolin and Chen, Ziyan and Li, Yanjun},
  title  = {When Should Models Adapt? {R}isk-Controlled Test-Time Adaptation for Out-of-Distribution ({OOD}) Generalization via Conformal Prediction},
  year   = {2026}
}
```

## Licence

MIT, see `LICENSE`.
