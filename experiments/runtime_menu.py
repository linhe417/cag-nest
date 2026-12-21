"""Wall-clock cost of running the whole update menu on one CIFAR domain, against one forward pass of f0.

Inputs are random tensors of CIFAR shape (the cost of the updates does not
depend on the pixel values); ResNet-20, 1000 points, one CPU thread, batch
sizes 16 and 128. The CAG-Nest decision itself is timed in runtime_point.py.
Output: results/runtime_menu.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import resnet_cifar as rc  # noqa: E402
import tta_modern as tm  # noqa: E402

MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta"]


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    src = rc.resnet20(ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt").eval()
    x = np.random.default_rng(0).standard_normal((1000, 3, 32, 32)).astype(np.float32)
    out = {"points": 1000, "threads": 1}
    for b in (16, 128):
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(x), b):
                src(torch.tensor(x[i:i + b]))
        res = {"f0 forward": time.perf_counter() - t0}
        for a in MENU:
            t0 = time.perf_counter()
            tm.run(src, x, a, b)
            res[a] = time.perf_counter() - t0
        res["menu total"] = sum(res[a] for a in MENU)
        out[f"b={b}"] = {k: round(v, 3) for k, v in res.items()}
        print(b, out[f"b={b}"], flush=True)
    json.dump(out, open(ROOT / "results" / "runtime_menu.json", "w"), indent=1)


if __name__ == "__main__":
    main()
