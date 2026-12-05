"""Decoders. Interface: fit(X, y, sess); score(X, sess, cand) -> (n, len(cand)), higher = better.

X: (n, n_units, n_bins) spike counts (trial-averaged per sample); y / cand: bank indices.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


def features(X, sess):
    """log1p counts, z-scored within each session (removes day-to-day gain/offset drift)."""
    F = np.log1p(X).reshape(len(X), -1)
    out = np.empty_like(F)
    for s in np.unique(sess):
        m = sess == s
        out[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-3)
    return out


def glyph_latent(glyphs, dim=128, sigma=1.5):
    """Image-model latent: PCA of blurred level-1 glyph renders. Returns (n_bank, dim), unit norm."""
    imgs = glyphs.render.astype(np.float32) / 255
    blurred = gaussian_filter(imgs, (0, sigma, sigma)).reshape(len(imgs), -1)
    pca = PCA(dim, random_state=0).fit(blurred[glyphs.level == 1])
    Z = pca.transform(blurred)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def _cosine(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return A @ B.T


class RidgeLatent:
    """spikes -> ridge -> glyph latent -> cosine to candidate latents."""

    def __init__(self, glyphs, alpha=3e3, dim=128):
        self.Z = glyph_latent(glyphs, dim)
        self.ridge = Ridge(alpha=alpha)

    def fit(self, X, y, sess):
        self.ridge.fit(features(X, sess), self.Z[y])

    def score(self, X, sess, cand):
        return _cosine(self.ridge.predict(features(X, sess)), self.Z[cand])


class Prototype:
    """Mean neural response per seen character; correlation to it. Unseen candidates score -inf."""

    def __init__(self, glyphs):
        pass

    def fit(self, X, y, sess):
        F = features(X, sess)
        self.classes = np.unique(y)
        self.P = np.stack([F[y == c].mean(0) for c in self.classes])

    def score(self, X, sess, cand):
        S = np.full((len(X), len(cand)), -np.inf)
        pos = {int(c): i for i, c in enumerate(self.classes)}
        cols = [j for j, c in enumerate(cand) if int(c) in pos]
        F = features(X, sess)
        S[:, cols] = _cosine(F - F.mean(1, keepdims=True),
                             self.P[[pos[int(cand[j])] for j in cols]])
        return S


# ---------------------------------------------------------------------------------------------
# Encoding model (glyph latent -> expected spike counts) inverted by a gain-invariant Poisson
# likelihood. Ideas from the public notebook "SiClink | Gain-invariant likelihood" (mufasasimon).
# ---------------------------------------------------------------------------------------------
WINDOWS = [(4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25)]  # in 10 ms bins: 40-60 ... 170-250 ms


def window_counts(X):
    """(n, units, 25 bins of 10 ms) -> (n, units * 6) counts in response windows."""
    return np.stack([X[:, :, a:b].sum(2) for a, b in WINDOWS], 2).reshape(len(X), -1)


def glyph_features(images):
    """Glyph latent: blurred ink at two scales + oriented 2nd-derivative energy at sigma 1, 2, 4."""
    I = images.astype(np.float32)
    fs = [gaussian_filter(I, (0, sg, sg))[:, st // 2::st, st // 2::st].reshape(len(I), -1)
          for sg, st in ((2, 4), (4, 8))]
    for s in (1, 2, 4):
        gxx = gaussian_filter(I, (0, s, s), order=(0, 0, 2))
        gyy = gaussian_filter(I, (0, s, s), order=(0, 2, 0))
        gxy = gaussian_filter(I, (0, s, s), order=(0, 1, 1))
        for th in np.arange(4) * np.pi / 4:
            d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
            p = max(3, 1.5 * s)
            fs.append(gaussian_filter(d ** 2, (0, p, p))[:, 4::8, 4::8].reshape(len(I), -1))
    return np.concatenate(fs, 1)


def _hungarian(S):
    r, c = linear_sum_assignment(-S)
    out = np.empty(len(S), int)
    out[r] = c
    return out


def gain_ll(counts, rate, w):
    """Poisson log-likelihood with the overall gain maximised out (scale-free in counts)."""
    rate = np.maximum(rate, 0.01)
    return (counts * w) @ np.log(rate).T - (counts * w).sum(1, keepdims=True) * np.log((rate * w).sum(1))[None]


class Encoding:
    def __init__(self, glyphs, lam=1.0, emp_w=0.0, rel_power=0.5, emp_w_new=0.25, rel_power_new=1.0):
        """emp_w / rel_power: known session (tasks 1, 3); *_new: unseen recording day (task 2).
        Defaults from the one-at-a-time sweep of 2026-12-06."""
        self.g, self.lam, self.emp_w, self.rel_power = glyphs, lam, emp_w, rel_power
        self.emp_w_new, self.rel_power_new = emp_w_new, rel_power_new
        self._feat = {}

    def _glyph_feats(self, idx):
        missing = [int(i) for i in idx if int(i) not in self._feat]
        if missing:
            for i, f in zip(missing, glyph_features(np.stack([self.g.submit_image(i) for i in missing]))):
                self._feat[i] = f
        return np.stack([self._feat[int(i)] for i in idx])

    def _kernel(self, A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
        return np.exp(-self.gamma * d2)

    def _krr(self, Y):
        m = Y.mean(0)
        return self.Kinv @ (Y - m), m

    def setup_kernel(self, classes):
        """RBF kernel ridge over the glyph latents of the training classes. Returns the kernel."""
        self.classes = classes
        G = self._glyph_feats(classes)
        self.mu, self.sd = G.mean(0), G.std(0) + 1e-6
        G = (G - self.mu) / self.sd
        d2 = (G ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * G @ G.T
        self.gamma = 1 / (2 * np.median(d2))
        self.G = G
        K = np.exp(-self.gamma * d2)
        self.Kinv = np.linalg.inv(K + self.lam * np.eye(len(K)))
        return K

    def krr_predict(self, Y, cand):
        """Fit KRR glyph latent -> Y (rows = self.classes) and predict rows for cand."""
        a, m = self._krr(Y)
        Gc = (self._glyph_feats(cand) - self.mu) / self.sd
        return self._kernel(Gc, self.G) @ a + m

    def fit(self, X, y, sess):
        F = window_counts(X)
        col = np.searchsorted(np.unique(y), y)
        K = self.setup_kernel(np.unique(y))

        self.sessions = np.unique(sess)
        self.emp, self.gain, self.fit_s, self.r = {}, {}, {}, {}
        rng = np.random.default_rng(1)
        half = rng.permutation(len(self.classes))
        HA, HB = half[: len(half) // 2], half[len(half) // 2:]
        KA = np.linalg.inv(K[np.ix_(HA, HA)] + self.lam * np.eye(len(HA)))
        for s in self.sessions:
            m = sess == s
            n = np.bincount(col[m], minlength=len(self.classes))[:, None]
            emp = np.zeros((len(self.classes), F.shape[1]), np.float64)
            np.add.at(emp, col[m], F[m])
            single = np.zeros_like(emp)
            single[col[m][::-1]] = F[m][::-1]          # one single trial per class (for reliability)
            emp = emp / np.maximum(n, 1)
            self.emp[s], self.gain[s] = emp, emp.mean(0)
            self.fit_s[s] = self._krr(emp)
            # reliability: held-out KRR prediction vs single-trial counts, per feature
            mA = emp[HA].mean(0)
            p = K[np.ix_(HB, HA)] @ (KA @ (emp[HA] - mA)) + mA
            o = single[HB]
            pc, oc = p - p.mean(0), o - o.mean(0)
            r = (pc * oc).sum(0) / np.sqrt((pc ** 2).sum(0) * (oc ** 2).sum(0) + 1e-12)
            self.r[s] = np.maximum(np.nan_to_num(r), 0)
        self.pool_emp = np.mean([self.emp[s] / np.maximum(self.gain[s], 1e-3) for s in self.sessions], 0)
        self.fit_pool = self._krr(self.pool_emp)

    def _rates(self, cand, s, F_block):
        """Expected counts for candidates in session s (or a new session, adapted to F_block)."""
        Gc = (self._glyph_feats(cand) - self.mu) / self.sd
        Kc = self._kernel(Gc, self.G)
        pa, pm = self.fit_pool
        pool = Kc @ pa + pm
        pos = np.searchsorted(self.classes, cand)
        seen = (pos < len(self.classes)) & (self.classes[np.minimum(pos, len(self.classes) - 1)] == cand)
        if s in self.emp:                                   # known session
            a, m = self.fit_s[s]
            rate = 0.5 * (Kc @ a + m) + 0.5 * pool * self.gain[s]
            if self.emp_w:
                rate[seen] = (1 - self.emp_w) * rate[seen] + self.emp_w * self.emp[s][pos[seen]]
            return rate, self._weights(self.r[s], self.rel_power)
        # new day: pooled template, rescaled per feature to the block's own mean rate
        base = pool.copy()
        if self.emp_w_new:
            base[seen] = (1 - self.emp_w_new) * base[seen] + self.emp_w_new * self.pool_emp[pos[seen]]
        gain = np.clip((F_block.mean(0) + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
        return base * gain, np.mean([self._weights(self.r[s], self.rel_power_new) for s in self.sessions], 0)

    @staticmethod
    def _weights(r, power):
        w = r ** power
        return w / max(w.mean(), 1e-12)

    def joint_assign(self, X, sess, cand, beta=0.2, sweeps=20):
        """Task 1: every session block shows the same chars once each -> refine all blocks jointly.

        A block's template for candidate c is mixed with the responses that the other blocks currently
        assign to c (rescaled to this block's mean rate), then re-assigned one-to-one. Returns the
        candidate position for every row of X.
        """
        F = window_counts(X)
        keys = list(np.unique(sess))
        rows = [np.flatnonzero(sess == k) for k in keys]
        C = [F[r] for r in rows]
        RW = [self._rates(cand, k.split(":")[-1], c) for k, c in zip(keys, C)]
        A = [_hungarian(gain_ll(c, rate, w)) for c, (rate, w) in zip(C, RW)]
        for _ in range(sweeps if beta else 0):
            changed = 0
            for i, (c_i, (rate, w)) in enumerate(zip(C, RW)):
                e = np.zeros_like(rate)
                for j, c_j in enumerate(C):
                    if j != i:
                        tmp = np.zeros_like(rate)
                        tmp[A[j]] = c_j * (c_i.mean(0) + 1e-3) / (c_j.mean(0) + 1e-3)
                        e += tmp
                a = _hungarian(gain_ll(c_i, (1 - beta) * rate + beta * e / (len(C) - 1), w))
                changed += (a != A[i]).sum()
                A[i] = a
            if changed == 0:
                break
        out = np.empty(len(X), int)
        for r, a in zip(rows, A):
            out[r] = a
        return out

    def score(self, X, sess, cand):
        F = window_counts(X)
        S = np.empty((len(X), len(cand)))
        for s in np.unique(sess):
            m = sess == s
            key = s.split(":")[-1]                          # predict.py tags test blocks "task:session"
            rate, w = self._rates(cand, key, F[m])
            S[m] = gain_ll(F[m], rate, w)
        return S


class Whitened:
    """Anscombe-transformed window counts, noise-whitened cosine to class templates.

    Templates: empirical class means for seen candidates (session-specific half + pooled half when the
    session is known), KRR prediction from the glyph latent for unseen candidates. Each block is
    centred on its own mean, which absorbs day-to-day offsets.
    """

    def __init__(self, glyphs, lam=1.0, shrink=0.2, emp_w=0.25):
        self.enc = Encoding(glyphs, lam=lam)
        self.shrink, self.emp_w = shrink, emp_w

    @staticmethod
    def _ans(X):
        return 2 * np.sqrt(window_counts(X) + 0.375)

    def fit(self, X, y, sess):
        A = self._ans(X)
        classes = np.unique(y)
        col = np.searchsorted(classes, y)
        self.enc.setup_kernel(classes)
        self.tmpl, resid = {}, []
        for s in np.unique(sess):
            m = sess == s
            As = A[m] - A[m].mean(0)
            t = np.zeros((len(classes), A.shape[1]))
            np.add.at(t, col[m], As)
            t /= np.maximum(np.bincount(col[m], minlength=len(classes)), 1)[:, None]
            self.tmpl[s] = t
            resid.append(As - t[col[m]])
        self.pool = np.mean(list(self.tmpl.values()), 0)
        R = np.concatenate(resid)
        C = np.cov(R, rowvar=False)
        C = (1 - self.shrink) * C + self.shrink * np.diag(np.diag(C))
        # whitening matrix W with W.T @ W = inv(C)
        vals, vecs = np.linalg.eigh(C)
        self.W = (vecs / np.sqrt(np.maximum(vals, 1e-6))).T

    def score(self, X, sess, cand):
        A = self._ans(X)
        classes = self.enc.classes
        pos = np.searchsorted(classes, cand)
        seen = (pos < len(classes)) & (classes[np.minimum(pos, len(classes) - 1)] == cand)
        S = np.empty((len(X), len(cand)))
        for s in np.unique(sess):
            m = sess == s
            key = s.split(":")[-1]
            src = 0.5 * self.tmpl[key] + 0.5 * self.pool if key in self.tmpl else self.pool
            T = self.enc.krr_predict(src, cand)        # glyph-latent smoothed templates (all candidates)
            T[seen] = (1 - self.emp_w) * T[seen] + self.emp_w * src[pos[seen]]
            x = (A[m] - A[m].mean(0)) @ self.W.T
            t = T @ self.W.T
            S[m] = _cosine(x, t)
        return S


class Blend:
    """Weighted sum of row-z-scored scores of several decoders."""

    def __init__(self, glyphs, w_enc=1.0, w_wht=1.0):
        self.parts = [(Encoding(glyphs), w_enc), (Whitened(glyphs), w_wht)]

    def fit(self, X, y, sess):
        for m, _ in self.parts:
            m.fit(X, y, sess)

    def score(self, X, sess, cand):
        z = lambda S: (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)  # noqa: E731
        return sum(w * z(m.score(X, sess, cand)) for m, w in self.parts)


class Hybrid:
    """Prototype when every candidate was seen in training (tasks 2/3), ridge-latent otherwise (task 1)."""

    def __init__(self, glyphs):
        self.ridge, self.proto = RidgeLatent(glyphs), Prototype(glyphs)

    def fit(self, X, y, sess):
        self.ridge.fit(X, y, sess)
        self.proto.fit(X, y, sess)

    def score(self, X, sess, cand):
        all_seen = np.isin(cand, self.proto.classes).all()
        return (self.proto if all_seen else self.ridge).score(X, sess, cand)


class Best:
    """Current best per task (val 2026-12-06): enc for seen candidates (tasks 2/3),
    enc + whitened z-blend for unseen candidates (task 1: 52.7 vs 48.3 OCF)."""

    def __init__(self, glyphs):
        self.enc, self.wht = Encoding(glyphs), Whitened(glyphs)

    def fit(self, X, y, sess):
        self.enc.fit(X, y, sess)
        self.wht.fit(X, y, sess)

    def score(self, X, sess, cand):
        S = self.enc.score(X, sess, cand)
        if np.isin(cand, self.enc.classes).all():
            return S
        z = lambda A: (A - A.mean(1, keepdims=True)) / np.maximum(A.std(1, keepdims=True), 1e-6)  # noqa: E731
        return z(S) + z(self.wht.score(X, sess, cand))


class Mix:
    """Weighted z-score blend of enc / wht / nn. Weights for seen candidates (tasks 2/3) and, with
    the u_ prefix, for unseen candidates (task 1). Models with zero weight in both are not fitted."""

    def __init__(self, glyphs, enc=1.0, wht=0.0, nn=1.0, u_enc=1.0, u_wht=1.0, u_nn=1.0):
        self.w_seen = {"enc": enc, "wht": wht, "nn": nn}
        self.w_unseen = {"enc": u_enc, "wht": u_wht, "nn": u_nn}
        make = {"enc": lambda: Encoding(glyphs), "wht": lambda: Whitened(glyphs),
                "nn": lambda: _contrastive(glyphs)}
        self.models = {k: make[k]() for k in make if self.w_seen[k] or self.w_unseen[k]}

    def fit(self, X, y, sess):
        for m in self.models.values():
            m.fit(X, y, sess)
        self.classes = np.unique(y)

    def score(self, X, sess, cand):
        w = self.w_seen if np.isin(cand, self.classes).all() else self.w_unseen
        z = lambda A: (A - A.mean(1, keepdims=True)) / np.maximum(A.std(1, keepdims=True), 1e-6)  # noqa: E731
        return sum(w[k] * z(m.score(X, sess, cand)) for k, m in self.models.items() if w[k])


def _contrastive(glyphs, **kw):
    from sic.nnmodel import Contrastive     # lazy: torch import only when used
    return Contrastive(glyphs, **kw)


REGISTRY = {"ridge": RidgeLatent, "proto": Prototype, "hybrid": Hybrid, "enc": Encoding,
            "wht": Whitened, "blend": Blend, "nn": _contrastive, "best": Best, "mix": Mix}
