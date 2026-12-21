"""XGBoost (CUDA) back end for the point models of rich_point.py.

Same features and comparable capacity: v1 uses 200 trees with learning rate
0.08 and up to 31 leaves, v2 deep uses 500 trees with learning rate 0.05, up
to 15 leaves and L2 penalty 1.0. Training runs on the GPU, prediction on the
CPU. Importing this module and calling use_gpu() replaces rich_point.fit.
"""
import numpy as np
import xgboost as xgb

import rich_point as rp
from cag import patterns

CLASSES = np.array([-1, 0, 1])


class Model:
    def __init__(self, booster):
        self.b = booster
        self.classes_ = CLASSES

    def predict_proba(self, X):
        return self.b.predict_proba(np.asarray(X, dtype=np.float32))


def fit(R, menu, fn, deep):
    Xs, ys = [], []
    for w in R:
        for a in menu:
            X, d = fn(w, menu, a)
            Xs.append(X)
            ys.append(patterns(w["y"], w["p0"], w["pa"][a])[d])
    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(int) + 1
    kw = dict(n_estimators=500, learning_rate=0.05, max_leaves=15, reg_lambda=1.0) if deep else \
        dict(n_estimators=200, learning_rate=0.08, max_leaves=31, reg_lambda=0.0)
    m = xgb.XGBClassifier(tree_method="hist", grow_policy="lossguide", max_depth=0, max_bin=255,
                          objective="multi:softprob", num_class=3, device="cuda", n_jobs=1,
                          random_state=0, **kw)
    m.fit(X, y)
    m.set_params(device="cpu")
    return Model(m)


def use_gpu():
    rp.fit = fit
