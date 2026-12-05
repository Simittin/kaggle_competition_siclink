"""Train on all training data, predict the three test sets, and build kaggle_submission.zip.

    python -m sic.predict --model ridge --out submissions/ridge_v1 [--assign]

Task 2/3 candidates: the 2,748 training characters (we submit the exact training picture, binarized).
Task 1 candidates: the 340 of the first 3,088 Guifan level-1 chars absent from training (rendered, binarized).
"""
import argparse
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from sic import ROOT
from sic.data import load_blocks, sample_counts
from sic.validate import BIN_MS, Glyphs

ADAPTER = ROOT / "raw/unz/kaggle_submission_adapter/kaggle_submission_adapter/convert_to_kaggle.py"
COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}


def choose(S, assign):
    if not assign:
        return S.argmax(1)
    r, c = linear_sum_assignment(-S)
    out = np.empty(len(S), int)
    out[r] = c
    return out


def main():
    from sic import models
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ridge", choices=sorted(models.REGISTRY))
    ap.add_argument("--out", required=True)
    ap.add_argument("--assign", action="store_true", help="one-to-one matching within each test block")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    glyphs = Glyphs()
    seen = glyphs.train_char
    train = load_blocks("train", bin_ms=BIN_MS)
    tests = {t: load_blocks("test", t, bin_ms=BIN_MS) for t in COUNTS}
    written = {t: 0 for t in COUNTS}

    for mouse in ("mice1", "mice2"):
        blocks = [b for b in train if b["mouse"] == mouse]
        X = np.concatenate([sample_counts(b) for b in blocks])
        y = np.concatenate([seen[b["target"]] for b in blocks])
        s = np.concatenate([np.full(len(b["target"]), b["session"]) for b in blocks])
        model = models.REGISTRY[args.model](glyphs)
        model.fit(X, y, s)
        for task, tblocks in tests.items():
            cand = glyphs.unseen if task == "task1" else seen
            for b in [b for b in tblocks if b["mouse"] == mouse]:
                Xt = sample_counts(b)
                st = np.full(len(Xt), f"{task}:{b['session']}")   # normalise each test block on its own
                pred = cand[choose(model.score(Xt, st, cand), args.assign)]
                (out / task).mkdir(exist_ok=True)
                for sid, k in zip(b["sample_ids"], pred):
                    img = (glyphs.submit_image(k) * 255).astype(np.uint8)
                    Image.fromarray(img, mode="L").save(out / task / f"{sid}.png")
                written[task] += len(pred)
                print(f"{mouse} {task} {b['session']}: {len(pred)} images", flush=True)

    assert written == COUNTS, written
    png_zip = out / "submission.zip"
    with zipfile.ZipFile(png_zip, "x") as z:
        for task in COUNTS:
            for p in sorted((out / task).glob("*.png")):
                z.write(p, f"{task}/{p.name}")
    subprocess.run([sys.executable, str(ADAPTER), str(png_zip), str(out / "kaggle_submission.zip")], check=True)


if __name__ == "__main__":
    main()
