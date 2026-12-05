"""Local validation that mimics the three test tasks on the labelled training data.

Per mouse (units differ between mice):
  task3: train on reps 0-2 of sessions 1-4, test single trials of rep 3.  Candidates: 2,748 train chars.
  task2: train on sessions 1-3, test session 4 (4 trials averaged).        Candidates: 2,748 train chars.
  task1: hold out 340 pictures entirely, test them per session (4 trials averaged; the real task has 20).
         Candidates: exactly the 340 held-out chars (the real task: 340 samples <-> 340 unseen chars).

Reports top-1 / top-5 retrieval accuracy and the real OCF on a random subsample.

    python -m sic.validate --model ridge
"""
import argparse
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from sic import ARTIFACTS, DATA
from sic.data import load_blocks, sample_counts

N_HELDOUT = 340
BIN_MS = 10


class Glyphs:
    """Bank lookups: bank index <-> training picture, and the binary image we would submit."""

    def __init__(self):
        z = np.load(ARTIFACTS / "bank.npz")
        self.chars, self.level, self.render = z["chars"], z["level"], z["images"]
        self.train_char = z["train_char"]                       # picture idx -> bank idx
        self.pictures = np.load(DATA / "train" / "pictures.npz")["images"]
        self.picture_of = {int(b): i for i, b in enumerate(self.train_char)}
        # Training pictures = first 3,088 Guifan level-1 chars minus 340; those 340 are the Task 1 set.
        self.unseen = np.setdiff1d(np.arange(3088), self.train_char)
        assert len(self.unseen) == 340

    def submit_image(self, bank_idx):
        """Binary float image: the exact training picture if we have it, else the rendered glyph."""
        p = self.picture_of.get(int(bank_idx))
        img = self.pictures[p] if p is not None else self.render[bank_idx]
        return (img >= 128).astype(np.float32)


def _take(block, mask_samples):
    """Average trials per sample and keep the masked samples."""
    return sample_counts(block)[mask_samples]


def make_splits(glyphs, seed=0):
    train = load_blocks("train", bin_ms=BIN_MS)
    rng = np.random.default_rng(seed)
    heldout_pics = rng.choice(len(glyphs.pictures), N_HELDOUT, replace=False)
    seen = glyphs.train_char
    for mouse in ("mice1", "mice2"):
        blocks = [b for b in train if b["mouse"] == mouse]

        def pack(task, tr, te, cand):
            """tr / te: lists of (block, sample mask). Returns one split dict."""
            def cat(parts):
                X = np.concatenate([_take(b, m) for b, m in parts])
                y = np.concatenate([seen[b["target"][m]] for b, m in parts])
                s = np.concatenate([np.full(m.sum(), b["session"]) for b, m in parts])
                return X, y, s
            Xtr, ytr, str_ = cat(tr)
            Xte, yte, ste = cat(te)
            return dict(task=task, mouse=mouse, Xtr=Xtr, ytr=ytr, str=str_,
                        Xte=Xte, yte=yte, ste=ste, cand=cand)

        # task3: single trials; every sample in a train block is one trial.
        yield pack("task3", [(b, b["rep"] < 3) for b in blocks],
                   [(b, b["rep"] == 3) for b in blocks], seen)

        # task2: cross-day; average the 4 trials of each picture in session 4.
        s4 = blocks[3]
        sc4 = sample_counts(s4)
        X4 = np.stack([sc4[s4["target"] == p].mean(0) for p in range(len(seen))])
        sp = pack("task2", [(b, np.ones(len(b["target"]), bool)) for b in blocks[:3]],
                  [(s4, s4["rep"] == 0)], seen)
        sp["Xte"], sp["yte"], sp["ste"] = X4, seen, np.full(len(seen), s4["session"])
        yield sp

        # task1: unseen characters; average 4 trials per held-out picture per session.
        hold = np.isin(np.arange(len(seen)), heldout_pics)
        sp = pack("task1", [(b, ~hold[b["target"]]) for b in blocks],
                  [(b, hold[b["target"]]) for b in blocks], None)  # test part replaced below
        Xs, ys, ss = [], [], []
        for b in blocks:
            sc = sample_counts(b)
            for p in heldout_pics:
                Xs.append(sc[b["target"] == p].mean(0)); ys.append(seen[p]); ss.append(b["session"])
        sp["Xte"], sp["yte"], sp["ste"] = np.stack(Xs), np.array(ys), np.array(ss)
        sp["cand"] = seen[heldout_pics]          # like the real task: 340 chars <-> 340 candidates
        yield sp


def _rz(S):
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)


def sinkhorn(S, temperature=0.5, iters=20):
    """Row-z-scored scores -> approx. posterior that respects 'each char once per block'."""
    L = _rz(S) / temperature
    L -= L.max(1, keepdims=True)
    for _ in range(iters):
        L -= np.logaddexp.reduce(L, axis=1, keepdims=True)
        L -= np.logaddexp.reduce(L, axis=0, keepdims=True)
    L -= np.logaddexp.reduce(L, axis=1, keepdims=True)
    return np.exp(L)


def decide(S, sess, cand, assign=False, mbr=None, sim=None, beta=0.25, temperature=0.5):
    """Candidate position per row. Decisions are made per session block.

    mbr=None      : argmax / Hungarian on raw scores
    mbr='assign'  : Hungarian on rz(S) + beta * rz(expected OCF)
    mbr='argmax'  : per-sample argmax of expected OCF under the Sinkhorn posterior (repeats allowed)
    """
    out = np.empty(len(S), int)
    sim_cc = None if sim is None else sim[np.ix_(cand, cand)]      # [submitted, true]
    for s in np.unique(sess):
        rows = np.flatnonzero(sess == s)
        Sb = S[rows]
        if mbr:
            E = sinkhorn(Sb, temperature) @ sim_cc.T                  # E[i, c] = sum_k p(k|i) OCF(c, k)
            if mbr == "argmax":
                out[rows] = E.argmax(1)
                continue
            Sb = _rz(Sb) + beta * _rz(E)
        if assign or mbr == "assign":
            r, c = linear_sum_assignment(-Sb)
            out[rows[r]] = c
        else:
            out[rows] = Sb.argmax(1)
    return out


def evaluate(model_factory, glyphs, n_ocf=0, assign=False, seed=0, tasks=("task1", "task2", "task3"),
             joint_beta=0.0, mbr=None, mbr_beta=0.25, sim=None, cache=None):
    from src.ocf.score import score as ocf
    rng = np.random.default_rng(seed)
    results = {}
    for sp in make_splits(glyphs, seed):
        if sp["task"] not in tasks:
            continue
        t0 = time.time()
        key = f"{sp['task']}_{sp['mouse']}"
        model = None
        if cache and key in cache:                                  # reuse scores, skip fitting
            S = cache[key]
        else:
            model = model_factory()
            model.fit(sp["Xtr"], sp["ytr"], sp["str"])
            S = model.score(sp["Xte"], sp["ste"], sp["cand"])      # (n_test, n_cand)
            if cache is not None:
                cache[key] = S
        if sp["task"] == "task1" and joint_beta and model is not None and hasattr(model, "joint_assign"):
            pred_pos = model.joint_assign(sp["Xte"], sp["ste"], sp["cand"], beta=joint_beta)
        else:  # each character appears at most once per session -> one-to-one matching / MBR
            pred_pos = decide(S, sp["ste"], sp["cand"], assign, mbr, sim, mbr_beta)
        pred = sp["cand"][pred_pos]
        col = {int(c): i for i, c in enumerate(sp["cand"])}
        true_score = S[np.arange(len(S)), [col[int(y)] for y in sp["yte"]]]
        top5 = ((S > true_score[:, None]).sum(1) < 5).mean()
        r = dict(acc=(pred == sp["yte"]).mean(), top5=top5, n=len(pred))
        if n_ocf:
            idx = rng.choice(len(pred), min(n_ocf, len(pred)), replace=False)
            P = np.stack([glyphs.submit_image(pred[i]) for i in idx])
            T = np.stack([glyphs.pictures[glyphs.picture_of[int(sp["yte"][i])]] >= 128 for i in idx])
            import torch
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            r["ocf"] = ocf(P, T, device=dev, batch_size=256).mean()
        results[(sp["task"], sp["mouse"])] = r
        print(f"{sp['task']} {sp['mouse']}: n={r['n']:5d} acc={r['acc']:.3f} top5={r['top5']:.3f}"
              + (f" OCF={r['ocf']:.1f}" if n_ocf else "") + f"  ({time.time() - t0:.0f}s)", flush=True)

    # Task score = mean over all its test images; mice weighted by sample count (as on Kaggle).
    final = []
    for task in tasks:
        rs = [results[(task, m)] for m in ("mice1", "mice2")]
        n = sum(r["n"] for r in rs)
        acc = sum(r["acc"] * r["n"] for r in rs) / n
        line = f"== {task}: acc={acc:.3f}"
        if n_ocf:
            o = np.mean([r["ocf"] for r in rs]); final.append(o); line += f" OCF~{o:.1f}"
        print(line)
    if n_ocf:
        print(f"== FINAL (mean of task OCF) ~ {np.mean(final):.1f}")
    return results


def main():
    from sic import models
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ridge", choices=sorted(models.REGISTRY))
    ap.add_argument("--ocf", type=int, default=0, help="OCF subsample size per task/mouse (0 = skip)")
    ap.add_argument("--assign", action="store_true", help="one-to-one matching per session")
    ap.add_argument("--tasks", default="task1,task2,task3")
    ap.add_argument("--joint", type=float, default=0.0, help="task1 cross-session refinement weight (0 = off)")
    ap.add_argument("--mbr", choices=["assign", "argmax"], default=None)
    ap.add_argument("--mbr-beta", type=float, default=0.25)
    ap.add_argument("--cache", action="store_true", help="cache/reuse score matrices (model changes: delete file)")
    ap.add_argument("--params", default="", help="model kwargs, e.g. lam=0.5,emp_w=0.4")
    args = ap.parse_args()
    kw = {k: float(v) for k, v in (p.split("=") for p in args.params.split(",") if p)}
    glyphs = Glyphs()
    sim = np.load(ARTIFACTS / "ocf_sim.npy") if args.mbr else None
    cache_path = ARTIFACTS / f"valscores_{args.model}.npz"
    cache = dict(np.load(cache_path)) if args.cache and cache_path.exists() else ({} if args.cache else None)
    n_cached = len(cache or {})
    evaluate(lambda: models.REGISTRY[args.model](glyphs, **kw), glyphs, args.ocf, args.assign,
             tasks=tuple(args.tasks.split(",")), joint_beta=args.joint,
             mbr=args.mbr, mbr_beta=args.mbr_beta, sim=sim, cache=cache)
    if cache is not None and len(cache) > n_cached:
        np.savez(cache_path, **cache)


if __name__ == "__main__":
    main()
