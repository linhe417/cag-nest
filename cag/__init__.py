"""CAG: certified adaptation gain.  Decide whether to adapt a model before
deploying the update, from unlabelled target data plus a labelled reference."""
from .bounds import (delta_bounds, population_robustness_value, stratum_lower_bound,
                     transductive_lcb, robustness_value, targeted_label_lcb,
                     random_label_lcb)
from .certify import (certify, default_strata, consensus_strata, patterns, reference_counts,
                      merge_counts, Decision)

from .conformal import domain_score, calibrate_gamma, grid_sup_score, grid_gamma
from .pattern_model import pointwise_lower, fit_pattern_model, pattern_probs, model_score, blend_probs

__all__ = [n for n in dir() if not n.startswith("_")]
