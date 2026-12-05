"""How good is each candidate glyph *on average* when it is the wrong character?

For every Guifan level-1 glyph c (binarized submit image) compute mean OCF against N random
training targets. Saves artifacts/generic_ocf.npz: bank_idx (3500,), mean (3500,), targets (N,).
Runs on GPU (~6 ms per pair).
"""
import numpy as np

from sic import ARTIFACTS
from sic.validate import Glyphs
from src.ocf.score import score

N_TARGETS = 128


def main():
    g = Glyphs()
    rng = np.random.default_rng(0)
    targets = rng.choice(len(g.pictures), N_TARGETS, replace=False)
    T = g.pictures[targets] >= 128
    cands = np.flatnonzero(g.level == 1)
    means = np.zeros(len(cands))
    for i, c in enumerate(cands):
        P = np.repeat(g.submit_image(c)[None], N_TARGETS, 0)
        s = score(P, T, device="cuda:0", batch_size=N_TARGETS)
        # Exclude the trivial self-match (score 100) if c is one of the targets.
        means[i] = s[g.train_char[targets] != c].mean()
        if i % 250 == 0:
            print(i, f"{means[:i + 1].max():.1f}", flush=True)
    np.savez(ARTIFACTS / "generic_ocf.npz", bank_idx=cands, mean=means, targets=targets)
    o = np.argsort(means)[::-1]
    print("best generic glyphs:", [(g.chars[cands[j]], round(means[j], 1)) for j in o[:10]])
    print("mean / max / min:", means.mean().round(1), means.max().round(1), means.min().round(1))


if __name__ == "__main__":
    main()
