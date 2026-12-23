"""Window feature extraction from keystroke timing / sequence structure."""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
from .generator import Session, digraph_factor

FEATURE_NAMES = [
    "log_len", "log_iki_mean", "log_iki_median", "iki_cv", "log_iki_p10",
    "log_iki_p90", "iki_p90_p10_ratio", "frac_iki_lt20", "frac_iki_lt50",
    "frac_iki_gt300", "frac_iki_gt800", "pause_rate", "log_max_iki",
    "log_hold_mean", "hold_cv", "frac_hold_lt15", "hold_iki_ratio",
    "iki_hold_corr", "iki_lag1_autocorr", "backspace_rate", "space_rate",
    "digit_rate", "upper_rate", "enter_rate", "unique_char_ratio",
    "char_entropy", "digraph_entropy", "digraph_repeat_rate",
    "max_fast_run_frac", "chars_per_sec_log", "digraph_cost_corr",
    "after_space_iki_ratio", "repeat_key_iki_ratio", "iki_skew_log",
    "segment_cv", "correction_pattern_rate",
]
N_FEATURES = len(FEATURE_NAMES)


def _entropy(counter, total):
    if total == 0:
        return 0.0
    p = np.array(list(counter.values()), float) / total
    return float(-(p * np.log2(p)).sum())


def _corr(a, b):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_features(s: Session) -> np.ndarray:
    keys = s.keys
    n = max(len(keys), 1)
    iki = np.asarray(s.iki_ms[1:], float) if len(s.iki_ms) > 1 else np.array([1.0])
    hold = np.asarray(s.hold_ms, float) if len(s.hold_ms) else np.array([1.0])
    iki = np.clip(iki, 0.1, None); hold = np.clip(hold, 0.1, None)
    log_iki = np.log(iki)
    # Longest run of very fast keys (paste / scanner signature), as fraction.
    fast = iki < 20; best = cur = 0
    for f in fast:
        cur = cur + 1 if f else 0; best = max(best, cur)
    digraphs = [keys[i - 1] + keys[i] for i in range(1, len(keys))]
    dc = Counter(digraphs)
    # Does timing follow human digraph motor cost? (mimicry: ~no relation)
    costs = np.array([digraph_factor(keys[i - 1], keys[i]) for i in range(1, len(keys))]) \
        if len(keys) > 1 else np.array([1.0])
    after_space = [iki[i - 1] for i in range(1, len(keys)) if keys[i - 1] == " " and i - 1 < len(iki)]
    repeat_iki = [iki[i - 1] for i in range(1, len(keys)) if keys[i] == keys[i - 1] and i - 1 < len(iki)]
    med = float(np.median(iki))
    # Segment burstiness: CV of mean iki over 4 segments.
    segs = [float(np.mean(x)) for x in np.array_split(iki, 4) if len(x)]
    seg_cv = float(np.std(segs) / (np.mean(segs) + 1e-9)) if len(segs) > 1 else 0.0
    corrections = sum(1 for i in range(1, len(keys)) if keys[i] == "\b")
    feats = [
        math.log(n), float(np.mean(log_iki)), float(np.log(med + 1)),
        float(np.std(iki) / (np.mean(iki) + 1e-9)),
        float(np.log(np.percentile(iki, 10) + 1)),
        float(np.log(np.percentile(iki, 90) + 1)),
        float(np.percentile(iki, 90) / (np.percentile(iki, 10) + 1e-9)),
        float(np.mean(iki < 20)), float(np.mean(iki < 50)),
        float(np.mean(iki > 300)), float(np.mean(iki > 800)),
        float(np.mean(iki > 350)), float(np.log(np.max(iki) + 1)),
        float(np.mean(np.log(hold))), float(np.std(hold) / (np.mean(hold) + 1e-9)),
        float(np.mean(hold < 15)), float(np.median(hold) / (med + 1e-9)),
        _corr(iki, hold[1:len(iki) + 1]) if len(hold) > len(iki) else _corr(iki, hold[:len(iki)]),
        _corr(iki[:-1], iki[1:]),
        keys.count("\b") / n, keys.count(" ") / n,
        sum(c.isdigit() for c in keys) / n, sum(c.isupper() for c in keys) / n,
        keys.count("\n") / n, len(set(keys)) / n,
        _entropy(Counter(keys), n), _entropy(dc, max(len(digraphs), 1)),
        (sum(v - 1 for v in dc.values() if v > 1) / max(len(digraphs), 1)),
        best / n, float(np.log(1000.0 / (np.mean(iki) + 1e-9))),
        _corr(costs[:len(iki)], log_iki),
        float(np.median(after_space) / (med + 1e-9)) if after_space else 1.0,
        float(np.median(repeat_iki) / (med + 1e-9)) if repeat_iki else 1.0,
        float(np.mean(((log_iki - log_iki.mean()) / (log_iki.std() + 1e-9)) ** 3)),
        seg_cv, corrections / n,
    ]
    x = np.asarray(feats, float)
    assert x.shape == (N_FEATURES,), x.shape
    return np.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)


def windows(sessions, window: int = 24, stride: int = 12):
    """Yield (feature_vector, label, session) for fixed-size windows.
    Short sessions (barcode / autofill) yield one whole-session window,
    so log_len itself is an informative, honest feature."""
    for s in sessions:
        if len(s) <= window:
            yield extract_features(s), s.label, s
        else:
            for start in range(0, len(s) - window + 1, stride):
                w = s.window(start, start + window)
                yield extract_features(w), s.label, s
            if (len(s) - window) % stride:
                w = s.window(len(s) - window, len(s))
                yield extract_features(w), s.label, s


def design_matrix(sessions, window=24, stride=12):
    rows = list(windows(sessions, window, stride))
    X = np.vstack([r[0] for r in rows]); y = np.array([r[1] for r in rows])
    owners = [r[2] for r in rows]
    return X, y, owners
