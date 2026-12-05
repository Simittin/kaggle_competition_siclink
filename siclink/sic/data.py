"""Load spike blocks as binned per-trial counts.

Each block (one mouse, one session, one split/task) becomes a dict:
  mouse, session, task       identifiers
  counts   (n_trials, n_units, n_bins) float32 spike counts per trial
  group    (n_trials,) sample index of each trial
  sample_ids (n_samples,)
  target   (n_samples,) training picture index (train only)
  rep      (n_samples,) occurrence number of that picture within the block (train only)
"""
import json

import numpy as np

from sic import DATA

SAMPLE_RATE, WINDOW_MS = 30_000, 250


def _counts(z, n_units, bin_ms):
    n_trials = len(z["trial_ptr"]) - 1
    n_bins = WINDOW_MS // bin_ms
    trial = np.repeat(np.arange(n_trials), np.diff(z["trial_ptr"]))
    tbin = np.minimum(z["spike_samples"] // (SAMPLE_RATE * bin_ms // 1000), n_bins - 1)
    flat = (trial * n_units + z["unit_index"]) * n_bins + tbin
    c = np.bincount(flat, minlength=n_trials * n_units * n_bins)
    return c.reshape(n_trials, n_units, n_bins).astype(np.float32)


def load_blocks(split, task=None, bin_ms=25):
    catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
    blocks = []
    for e in catalog["blocks"]:
        if e["split"] != split or (task and e["task"] != task):
            continue
        with np.load(DATA / e["path"], allow_pickle=False) as z:
            b = dict(mouse=e["mouse"], session=e["session"], task=e["task"],
                     counts=_counts(z, e["n_units"], bin_ms),
                     group=np.repeat(np.arange(len(z["sample_ids"])), np.diff(z["group_ptr"])),
                     sample_ids=z["sample_ids"])
            if "target" in z:
                t = z["target"]
                b["target"] = t
                rep = np.zeros(len(t), int)
                seen = {}
                for i, p in enumerate(t):
                    rep[i] = seen.get(p, 0)
                    seen[p] = rep[i] + 1
                b["rep"] = rep
        blocks.append(b)
    return sorted(blocks, key=lambda b: (b["mouse"], b["session"]))


def sample_counts(block):
    """Average trial counts within each sample -> (n_samples, n_units, n_bins)."""
    n = len(block["sample_ids"])
    out = np.zeros((n,) + block["counts"].shape[1:], np.float32)
    np.add.at(out, block["group"], block["counts"])
    return out / np.bincount(block["group"], minlength=n)[:, None, None]
