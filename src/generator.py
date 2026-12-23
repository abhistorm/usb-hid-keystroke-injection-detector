"""Synthetic USB HID keystroke-stream generator.

All data are simulated. No real keystrokes, credentials, payloads or device
traces are used. Text content is generic placeholder prose / codes; the
signal of interest is timing and sequence structure, not content semantics.
Defensive use only: detecting automated injection-like typing.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import numpy as np

HUMAN_FAMILIES = ["human_typist"]
HARD_NEGATIVE_FAMILIES = ["fast_gamer", "password_manager", "barcode_scanner",
                          "accessibility_switch"]
ATTACK_FAMILIES = ["fixed_delay", "randomised_mimicry", "slow_drip", "paste_burst"]
SEEN_ATTACK_FAMILIES = ["fixed_delay", "slow_drip", "paste_burst"]
UNSEEN_ATTACK_FAMILY = "randomised_mimicry"

_PHRASES = [
    "the quick brown fox jumps over the lazy dog ",
    "please review the meeting notes from yesterday afternoon ",
    "the package should arrive before the end of the week ",
    "remember to water the plants and check the mailbox ",
    "our team finished the report and shared it with everyone ",
    "the train leaves from platform four in the morning ",
    "she opened the window and listened to the rain outside ",
    "we need to buy bread milk eggs and fresh vegetables ",
    "the library closes early on sunday during the winter ",
    "he wrote a short letter and placed it on the table ",
    "the garden looks beautiful when the flowers are blooming ",
    "please save the document before closing the application ",
    "the children played football in the park after school ",
    "a gentle breeze moved through the trees near the river ",
    "the museum exhibition includes paintings from many countries ",
    "thank you for your help with the project last month ",
]
_LEFT = set("qwertasdfgzxcvb12345")
_RIGHT = set("yuiophjklnm67890")


@dataclass
class Session:
    keys: list
    iki_ms: np.ndarray          # inter-key interval before each key (first = 0)
    hold_ms: np.ndarray         # key hold duration
    label: int                  # 1 = injection-like, 0 = benign
    family: str
    typist_id: int              # human/device instance id (for split hygiene)
    split: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.keys)

    def window(self, start: int, end: int) -> "Session":
        return Session(self.keys[start:end], self.iki_ms[start:end].copy(),
                       self.hold_ms[start:end].copy(), self.label, self.family,
                       self.typist_id, self.split, dict(self.meta))


@dataclass
class TypistProfile:
    typist_id: int
    median_iki: float
    sigma: float
    hold_mean: float
    hold_sigma: float
    error_rate: float
    pause_rate: float
    burstiness: float


def make_profile(typist_id: int, rng: np.random.Generator) -> TypistProfile:
    # Deterministic per-typist profile, independent of session rng stream order.
    r = np.random.default_rng(10_000 + typist_id)
    return TypistProfile(
        typist_id=typist_id,
        median_iki=float(r.uniform(105, 290)),
        sigma=float(r.uniform(0.32, 0.62)),
        hold_mean=float(r.uniform(65, 145)),
        hold_sigma=float(r.uniform(0.25, 0.5)),
        error_rate=float(r.uniform(0.005, 0.045)),
        pause_rate=float(r.uniform(0.01, 0.06)),
        burstiness=float(r.uniform(0.0, 0.45)),
    )


def digraph_factor(prev: str, cur: str) -> float:
    """Human motor cost of a digraph: same-hand / repeat / shift are slower."""
    if prev == cur:
        f = 1.25
    elif prev in _LEFT and cur in _LEFT or prev in _RIGHT and cur in _RIGHT:
        f = 1.18
    elif prev == " " or cur == " ":
        f = 1.10
    else:
        f = 0.88
    if cur.isupper() or cur in "!?.,;:'\"":
        f *= 1.35
    if cur.isdigit():
        f *= 1.15
    return f


def _text(rng, target: int) -> list:
    out = []
    while len(out) < target:
        out.extend(list(_PHRASES[rng.integers(len(_PHRASES))]))
    keys = out[:target]
    # Occasional capitalisation / punctuation, as in ordinary prose.
    for i in range(len(keys)):
        if i == 0 or (i > 1 and keys[i - 2] == "." ):
            keys[i] = keys[i].upper()
    return keys


def _human_session(profile: TypistProfile, rng, family="human_typist") -> Session:
    target = int(rng.integers(70, 115))
    raw = _text(rng, target)
    keys, iki, hold = [], [], []
    burst = 1.0
    for i, ch in enumerate(raw):
        if rng.random() < 0.08:  # burst state drifts
            burst = float(np.clip(rng.normal(1.0, profile.burstiness), 0.55, 1.7))
        prev = keys[-1] if keys else " "
        base = profile.median_iki * digraph_factor(prev, ch) * burst
        t = float(rng.lognormal(np.log(max(base, 1.0)), profile.sigma))
        if rng.random() < profile.pause_rate:      # thinking pause
            t += float(rng.uniform(350, 1600))
        if ch == " " and rng.random() < 0.25:
            t += float(rng.uniform(80, 420))
        # Typo + correction: wrong key, short hesitation, backspace, retype.
        if ch.isalpha() and rng.random() < profile.error_rate:
            wrong = chr(ord('a') + int(rng.integers(26)))
            keys.append(wrong); iki.append(t)
            hold.append(float(rng.lognormal(np.log(profile.hold_mean), profile.hold_sigma)))
            keys.append("\b"); iki.append(float(rng.uniform(90, 320)))
            hold.append(float(rng.lognormal(np.log(profile.hold_mean * 0.8), profile.hold_sigma)))
            t = float(rng.uniform(70, 260))
        keys.append(ch); iki.append(0.0 if not iki and i == 0 else t)
        hold.append(float(rng.lognormal(np.log(profile.hold_mean), profile.hold_sigma)))
    if rng.random() < 0.5:
        keys.append("\n"); iki.append(float(rng.uniform(150, 600)))
        hold.append(float(rng.lognormal(np.log(profile.hold_mean), profile.hold_sigma)))
    iki[0] = 0.0
    return Session(keys, np.asarray(iki, float), np.asarray(hold, float),
                   0, family, profile.typist_id,
                   meta={"median_iki_profile": profile.median_iki})


def _fixed_keys(rng, target):
    return _text(rng, target)


def _attack_session(family: str, instance: int, rng) -> Session:
    target = int(rng.integers(75, 115))
    keys = _fixed_keys(rng, target)
    n = len(keys)
    if family == "fixed_delay":
        delay = float(rng.choice([8, 12, 20, 25, 35]))
        iki = np.abs(rng.normal(delay, 0.8, n)); hold = np.abs(rng.normal(6, 1.0, n))
    elif family == "paste_burst":
        iki = rng.uniform(0.5, 5.0, n); hold = rng.uniform(1, 4, n)
    elif family == "slow_drip":
        delay = float(rng.uniform(320, 520))
        iki = np.abs(rng.normal(delay, 9, n)); hold = np.abs(rng.normal(22, 2.5, n))
    elif family == "randomised_mimicry":
        # Human-like marginal timing with only weak (sqrt) digraph dependence,
        # rare pauses and no corrections: the held-out family. Deliberately
        # overlapping with fast human typists so the task is not trivial.
        median = float(rng.uniform(120, 210))
        costs = np.array([digraph_factor(keys[i - 1], keys[i]) if i else 1.0
                          for i in range(n)])
        iki = rng.lognormal(np.log(median * np.sqrt(costs)), 0.42)
        mask = rng.random(n) < 0.01
        iki[mask] += rng.uniform(300, 900, mask.sum())
        hold = rng.lognormal(np.log(float(rng.uniform(34, 56))), 0.26, n)
    else:
        raise ValueError(f"unknown attack family {family}")
    keys = keys + ["\n"]; iki = np.append(iki, iki[-1]); hold = np.append(hold, hold[-1])
    iki[0] = 0.0
    return Session(keys, iki.astype(float), hold.astype(float), 1, family, instance)


def _hard_negative(family: str, instance: int, rng) -> Session:
    if family == "fast_gamer":
        pool = list("wasd") + [" ", "w", "a", "s", "d", "q", "e", "r", "1", "2"]
        n = int(rng.integers(55, 95))
        keys = [pool[i] for i in rng.integers(0, len(pool), n)]
        # Bursty: rapid combos separated by short repositioning pauses.
        iki = rng.lognormal(np.log(68), 0.38, n)
        mask = rng.random(n) < 0.07
        iki[mask] += rng.uniform(180, 650, mask.sum())
        hold = rng.lognormal(np.log(48), 0.45, n)
    elif family == "password_manager":
        # Short autofill burst (placeholder characters only), then stops.
        n = int(rng.integers(16, 27))
        alphabet = list("abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789!@#")
        keys = [alphabet[i] for i in rng.integers(0, len(alphabet), n)]
        iki = rng.uniform(1.5, 9.0, n); hold = rng.uniform(2, 6, n)
    elif family == "barcode_scanner":
        n = 13
        keys = [str(int(d)) for d in rng.integers(0, 10, n)] + ["\n"]
        iki = np.abs(rng.normal(11, 1.2, n + 1)); hold = np.abs(rng.normal(5, 0.8, n + 1))
    elif family == "accessibility_switch":
        keys = _text(rng, int(rng.integers(32, 55)))
        n = len(keys)
        iki = rng.lognormal(np.log(780), 0.35, n)
        mask = rng.random(n) < 0.05
        iki[mask] += rng.uniform(600, 1800, mask.sum())
        hold = rng.lognormal(np.log(240), 0.4, n)
        # Occasional correction, like a human.
        if rng.random() < 0.6 and n > 10:
            pos = int(rng.integers(5, n - 2)); keys.insert(pos, "\b")
            iki = np.insert(iki, pos, rng.uniform(500, 1100))
            hold = np.insert(hold, pos, rng.uniform(150, 320))
    else:
        raise ValueError(f"unknown hard-negative family {family}")
    iki = np.asarray(iki, float); iki[0] = 0.0
    return Session(list(keys), iki, np.asarray(hold, float), 0, family, instance)


def generate_dataset(seed: int = 42) -> dict:
    """Splits disjoint by typist/device instance; randomised_mimicry is
    present ONLY in test (unseen attack family)."""
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    # Human typists: train 0-39, val 40-49, test 50-69 (disjoint people).
    plan = {"train": (range(0, 40), 6), "val": (range(40, 50), 6), "test": (range(50, 70), 6)}
    for split, (ids, per) in plan.items():
        for tid in ids:
            prof = make_profile(tid, rng)
            for _ in range(per):
                s = _human_session(prof, rng); s.split = split; splits[split].append(s)
    # Hard negatives: device instances offset per split (disjoint instances).
    hn_counts = {"train": 40, "val": 15, "test": 25}
    offsets = {"train": 1000, "val": 2000, "test": 3000}
    for split, count in hn_counts.items():
        for fi, fam in enumerate(HARD_NEGATIVE_FAMILIES):
            for i in range(count):
                s = _hard_negative(fam, offsets[split] + fi * 100 + i, rng)
                s.split = split; splits[split].append(s)
    # Attacks: seen families everywhere; unseen family test-only.
    atk_counts = {"train": 120, "val": 40, "test": 60}
    for split, count in atk_counts.items():
        for fi, fam in enumerate(SEEN_ATTACK_FAMILIES):
            for i in range(count):
                s = _attack_session(fam, 5000 + offsets[split] + fi * 1000 + i, rng)
                s.split = split; splits[split].append(s)
    for i in range(80):
        s = _attack_session(UNSEEN_ATTACK_FAMILY, 9000 + i, rng)
        s.split = "test"; splits["test"].append(s)
    for split in splits:
        rng.shuffle(splits[split])
    return splits


def session_fingerprint(s: Session) -> str:
    h = hashlib.sha256()
    h.update("".join(s.keys).encode()); h.update(np.round(s.iki_ms, 3).tobytes())
    return h.hexdigest()[:16]
