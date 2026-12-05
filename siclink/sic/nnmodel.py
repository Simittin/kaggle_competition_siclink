"""Contrastive neural decoder: spikes -> latent <- glyph features (CLIP-style), trained on GPU.

Neural encoder : log1p counts (units x 25 bins of 10 ms), z-scored per session
                 -> unit mixing -> temporal conv -> attention pooling -> 256-d latent
Glyph encoder  : standardized glyph features (same as the encoding model) -> MLP -> 256-d latent
Loss           : symmetric InfoNCE over the batch. Augmentation: average 1-4 random trials of the same
                 (session, char) so the network sees single-trial and averaged inputs (tests use 1/4/20).
Score          : cosine(neural latent, candidate glyph latent).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sic.models import glyph_features


def _norm_blocks(X, sess):
    """log1p, then z-score each session block on its own statistics."""
    L = np.log1p(X).astype(np.float32)
    out = np.empty_like(L)
    for s in np.unique(sess):
        m = sess == s
        mu = L[m].mean((0, 2), keepdims=True)
        sd = L[m].std((0, 2), keepdims=True) + 1e-3
        out[m] = (L[m] - mu) / sd
    return out


class NeuralEncoder(nn.Module):
    def __init__(self, n_units, dim=256, hidden=256, drop=0.3):
        super().__init__()
        self.unit_drop = nn.Dropout(0.1)
        self.mix = nn.Sequential(nn.Conv1d(n_units, hidden, 1), nn.GELU(), nn.Dropout(drop))
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU())
        self.attn = nn.Conv1d(hidden, 1, 1)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(hidden, dim))

    def forward(self, x):                        # x: (B, units, time)
        h = self.mix(self.unit_drop(x))
        h = h + self.temporal(h)
        a = torch.softmax(self.attn(h), dim=-1)
        pooled = torch.cat([(h * a).sum(-1), h.mean(-1)], 1)
        return F.normalize(self.head(pooled), dim=-1)


class GlyphEncoder(nn.Module):
    def __init__(self, n_in, dim=256, hidden=512, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim))

    def forward(self, g):
        return F.normalize(self.net(g), dim=-1)


class Contrastive:
    def __init__(self, glyphs, epochs=40, batch=512, lr=1e-3, wd=1e-2, seed=0):
        self.g, self.epochs, self.batch, self.lr, self.wd, self.seed = glyphs, int(epochs), int(batch), lr, wd, int(seed)
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._feat = {}

    def _gfeat(self, idx):
        missing = [int(i) for i in idx if int(i) not in self._feat]
        if missing:
            for i, f in zip(missing, glyph_features(np.stack([self.g.submit_image(i) for i in missing]))):
                self._feat[i] = f
        G = np.stack([self._feat[int(i)] for i in idx])
        return (G - self.mu) / self.sd if hasattr(self, "mu") else G

    def fit(self, X, y, sess):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xn = torch.tensor(_norm_blocks(X, sess), device=self.dev)
        classes = np.unique(y)
        G = self._gfeat(classes)
        self.mu, self.sd = G.mean(0), G.std(0) + 1e-6
        Gt = torch.tensor((G - self.mu) / self.sd, dtype=torch.float32, device=self.dev)
        col = np.searchsorted(classes, y)

        # rows of each (session, class) group, for trial-averaging augmentation
        keys = np.unique(sess, return_inverse=True)[1] * len(classes) + col
        order = np.argsort(keys, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1]
        group_of_row = np.empty(len(y), int)
        group_of_row[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(y)]))
        sizes = np.diff(np.r_[starts, len(y)])

        self.net = NeuralEncoder(X.shape[1]).to(self.dev)
        self.gnet = GlyphEncoder(G.shape[1]).to(self.dev)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), device=self.dev))
        params = list(self.net.parameters()) + list(self.gnet.parameters()) + [self.logit_scale]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * (len(y) // self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        col_t = torch.tensor(col, device=self.dev)

        for _ in range(self.epochs):
            self.net.train(); self.gnet.train()
            perm = rng.permutation(len(y))
            for b in range(len(y) // self.batch):
                rows = perm[b * self.batch:(b + 1) * self.batch]
                # drop duplicate classes inside the batch (they would be false negatives)
                _, keep = np.unique(col[rows], return_index=True)
                rows = rows[keep]
                # average k random trials of the same (session, class), k in 1..4
                k = rng.integers(1, 5, len(rows))
                g = group_of_row[rows]
                x = torch.zeros((len(rows),) + Xn.shape[1:], device=self.dev)
                for j in range(4):
                    pick = order[starts[g] + rng.integers(0, sizes[g])]
                    use = torch.tensor(j < k, device=self.dev, dtype=torch.float32)[:, None, None]
                    x += Xn[pick] * use
                x /= torch.tensor(k, device=self.dev, dtype=torch.float32)[:, None, None]
                zn = self.net(x)
                zg = self.gnet(Gt[col_t[rows]])
                logits = self.logit_scale.exp().clamp(max=100) * zn @ zg.T
                target = torch.arange(len(rows), device=self.dev)
                loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        self.net.eval(); self.gnet.eval()

    @torch.no_grad()
    def score(self, X, sess, cand):
        Xn = torch.tensor(_norm_blocks(X, sess), device=self.dev)
        zn = torch.cat([self.net(Xn[i:i + 4096]) for i in range(0, len(Xn), 4096)])
        zg = self.gnet(torch.tensor(self._gfeat(cand), dtype=torch.float32, device=self.dev))
        return (zn @ zg.T).cpu().numpy()
