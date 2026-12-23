"""Streaming detector: score sliding windows, alarm after k consecutive
windows above threshold; latency is measured in keys until the alarm."""
from __future__ import annotations
import numpy as np
from .features import extract_features


class StreamingDetector:
    def __init__(self, model, threshold=0.5, window=24, stride=6, confirm=2):
        self.model, self.threshold = model, threshold
        self.window, self.stride, self.confirm = window, stride, confirm

    def window_scores(self, session):
        """Return list of (end_key_index_1based, probability)."""
        n = len(session)
        if n <= self.window:
            p = float(self.model.predict_proba(extract_features(session)[None])[0])
            return [(n, p)]
        ends = list(range(self.window, n + 1, self.stride))
        if ends[-1] != n:
            ends.append(n)
        X = np.vstack([extract_features(session.window(e - self.window, e)) for e in ends])
        return list(zip(ends, self.model.predict_proba(X).tolist()))

    def detect(self, session):
        """Return (alarmed, latency_keys_or_None, max_probability)."""
        scores = self.window_scores(session)
        run = 0
        for end, p in scores:
            run = run + 1 if p >= self.threshold else 0
            if run >= self.confirm:
                return True, int(end), float(max(s for _, s in scores))
        # Short sessions get a single window: one score is the whole evidence.
        if len(scores) == 1 and scores[0][1] >= self.threshold:
            return True, int(scores[0][0]), float(scores[0][1])
        return False, None, float(max(s for _, s in scores))
