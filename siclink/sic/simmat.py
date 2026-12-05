"""Pairwise "if I submit glyph c and the truth is k, what OCF do I get" matrix for MBR decoding.

Covers bank indices 0..3087 (= 2,748 training chars + 340 Task-1 chars).
  1. proxy similarity for all pairs: cosine of standardized glyph features
  2. exact GPU OCF on 20k random pairs -> isotonic calibration proxy -> OCF
  3. exact GPU OCF for each char's top-K proxy neighbours (both directions)
Saves artifacts/ocf_sim.npy: float32 (3088, 3088), row = submitted glyph, column = true glyph.

    python -m sic.simmat [--k 30]
"""
import argparse
import time

import numpy as np
from sklearn.isotonic import IsotonicRegression

from sic import ARTIFACTS
from sic.models import glyph_features
from sic.validate import Glyphs
from src.ocf.score import score

N = 3088


def exact(P, T, pairs, chunk=4096):
    out = np.empty(len(pairs), np.float32)
    for s in range(0, len(pairs), chunk):
        p = pairs[s:s + chunk]
        out[s:s + chunk] = score(P[p[:, 0]], T[p[:, 1]], device="cuda:0", batch_size=256)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=30)
    args = ap.parse_args()
    g = Glyphs()
    imgs = np.stack([g.submit_image(i) for i in range(N)])          # binary float
    P, T = imgs, imgs >= 0.5

    t0 = time.time()
    F = glyph_features(imgs)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    proxy = (F @ F.T).astype(np.float32)
    print(f"proxy done ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(0)
    rand = rng.integers(0, N, (20000, 2))
    rand = rand[rand[:, 0] != rand[:, 1]]
    r_ocf = exact(P, T, rand)
    print(f"random pairs: OCF mean {r_ocf.mean():.1f}, corr(proxy, OCF) = "
          f"{np.corrcoef(proxy[rand[:, 0], rand[:, 1]], r_ocf)[0, 1]:.3f} ({time.time() - t0:.0f}s)", flush=True)

    nb = np.argsort(-proxy, axis=1)[:, 1:args.k + 1]                 # skip self
    near = np.stack([np.repeat(np.arange(N), args.k), nb.ravel()], 1)
    near = np.unique(np.concatenate([near, near[:, ::-1]]), axis=0)  # OCF is asymmetric: both directions
    n_ocf = exact(P, T, near)
    print(f"near pairs: {len(near)}, OCF mean {n_ocf.mean():.1f}, corr = "
          f"{np.corrcoef(proxy[near[:, 0], near[:, 1]], n_ocf)[0, 1]:.3f} ({time.time() - t0:.0f}s)", flush=True)

    x = np.concatenate([proxy[rand[:, 0], rand[:, 1]], proxy[near[:, 0], near[:, 1]]])
    y = np.concatenate([r_ocf, n_ocf])
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    sim = iso.predict(proxy.ravel()).reshape(N, N).astype(np.float32)
    sim[near[:, 0], near[:, 1]] = n_ocf
    np.fill_diagonal(sim, 100.0)
    np.save(ARTIFACTS / "ocf_sim.npy", sim)
    held = rng.choice(len(rand), 2000, replace=False)
    err = np.abs(iso.predict(proxy[rand[held, 0], rand[held, 1]]) - r_ocf[held]).mean()
    print(f"saved ocf_sim.npy; calibrated-proxy MAE on random pairs {err:.2f} OCF; "
          f"top-1 neighbour OCF mean {n_ocf.max() if len(n_ocf) else 0:.1f} max ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
