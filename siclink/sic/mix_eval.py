"""Evaluate weighted blends of cached validation scores (no refitting).

Each model's scores come from artifacts/valscores_<model>.npz (python -m sic.validate --model M --cache).
Blend = sum_m w_m * rowwise-zscore(S_m), then Hungarian per session block, real OCF on a subsample.

    python -m sic.mix_eval "enc=1,nn=1" "enc=1,nn=1,wht=1" ...
"""
import sys

import numpy as np

from sic import ARTIFACTS
from sic.validate import Glyphs, evaluate


def _z(S):
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)


def main():
    glyphs = Glyphs()
    cached = {}
    for spec in sys.argv[1:]:
        weights = {k: float(v) for k, v in (p.split("=") for p in spec.split(","))}
        for m in weights:
            if m not in cached:
                cached[m] = dict(np.load(ARTIFACTS / f"valscores_{m}.npz"))
        keys = next(iter(cached.values())).keys()
        mixed = {k: sum(w * _z(cached[m][k]) for m, w in weights.items()) for k in keys}
        print(f"### {spec}", flush=True)
        evaluate(None, glyphs, n_ocf=1000, assign=True, cache=mixed)


if __name__ == "__main__":
    main()
