"""Render the GB2312 glyph bank and label every training picture with its character.

Output: artifacts/bank.npz with
  chars        (6763,)  unicode characters
  images       (6763, 64, 64) uint8 rendered glyphs
  train_char   (2748,)  bank index of each training picture
  train_dist   (2748,)  mean abs pixel error of that match (0..1)
  second_dist  (2748,)  error of the runner-up match (ambiguity check)
"""
import numpy as np

from sic import ARTIFACTS, DATA
from sic.glyphs import Renderer, gb2312_chars


def main():
    chars = gb2312_chars()
    render = Renderer()
    bank = np.stack([render(c) for c in chars])
    train = np.load(DATA / "train" / "pictures.npz")["images"]

    b = bank.reshape(len(bank), -1).astype(np.float32) / 255
    t = train.reshape(len(train), -1).astype(np.float32) / 255
    # Squared L2 via matmul, then pick the two nearest bank glyphs per training picture.
    d2 = (t**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * t @ b.T
    order = np.argsort(d2, axis=1)[:, :2]
    best, second = order[:, 0], order[:, 1]
    mae = lambda j: np.abs(t - b[j]).mean(1)  # noqa: E731

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez_compressed(ARTIFACTS / "bank.npz", chars=np.array(chars), images=bank,
                        train_char=best, train_dist=mae(best), second_dist=mae(second))
    dist, sec = mae(best), mae(second)
    print(f"bank {bank.shape}, unique train labels {len(set(best))}/{len(train)}")
    print("match MAE   pct [0,50,90,99,100]:", np.percentile(dist, [0, 50, 90, 99, 100]).round(4))
    print("runner-up   pct [0,1,50]:        ", np.percentile(sec, [0, 1, 50]).round(4))
    print("worst matches:", [(int(i), chars[best[i]], round(float(dist[i]), 4)) for i in np.argsort(dist)[-5:]])
    level1 = sum(chars.index(chars[j]) < 3755 for j in best)
    print(f"train chars in GB2312 level-1 (first 3755): {level1}/{len(train)}")


if __name__ == "__main__":
    main()
