"""Render the glyph bank and label every training picture with its character.

Output: artifacts/bank.npz with
  chars        (K,)        unicode characters (Guifan level 1, level 2, then rest of GB2312)
  level        (K,)        1 / 2 = Guifan level, 3 = GB2312-only
  images       (K, 64, 64) uint8 rendered glyphs
  train_char   (2748,)     bank index of each training picture
  train_dist   (2748,)     mean abs pixel error of that match (0..1)
  second_dist  (2748,)     error of the runner-up match (ambiguity check)
"""
import numpy as np

from sic import ARTIFACTS, DATA
from sic.glyphs import Renderer, bank_chars


def main():
    chars, level = bank_chars()
    level = np.array(level)
    render = Renderer()
    bank = np.stack([render(c) for c in chars])
    train = np.load(DATA / "train" / "pictures.npz")["images"]

    b = bank.reshape(len(bank), -1).astype(np.float32) / 255
    t = train.reshape(len(train), -1).astype(np.float32) / 255
    # Squared L2 via matmul, then pick the two nearest bank glyphs per training picture.
    d2 = (t**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * t @ b.T
    order = np.argsort(d2, axis=1)[:, :2]
    best, second = order[:, 0], order[:, 1]
    dist = np.abs(t - b[best]).mean(1)
    sec = np.abs(t - b[second]).mean(1)

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez_compressed(ARTIFACTS / "bank.npz", chars=np.array(chars), level=level, images=bank,
                        train_char=best, train_dist=dist, second_dist=sec)
    print(f"bank {bank.shape}, unique train labels {len(set(best))}/{len(train)}")
    print("match MAE pct [0,50,90,99,100]:", np.percentile(dist, [0, 50, 90, 99, 100]).round(4))
    print("worst matches:", [(int(i), chars[best[i]], round(float(dist[i]), 4)) for i in np.argsort(dist)[-3:]])
    for lv in (1, 2, 3):
        print(f"train chars at level {lv}: {(level[best] == lv).sum()}  (bank has {(level == lv).sum()})")


if __name__ == "__main__":
    main()
