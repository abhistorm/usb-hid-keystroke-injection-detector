import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generator import (generate_dataset, make_profile, digraph_factor,
                           ATTACK_FAMILIES, HARD_NEGATIVE_FAMILIES,
                           UNSEEN_ATTACK_FAMILY, session_fingerprint, Session)
from src.features import extract_features, FEATURE_NAMES, design_matrix, windows
from src.model import MLPClassifier, threshold_rule_scores
from src.streaming import StreamingDetector
from src import metrics as M


@pytest.fixture(scope="module")
def data():
    return generate_dataset(seed=42)


@pytest.fixture(scope="module")
def trained(data):
    X, y, _ = design_matrix(data["train"][:300])
    return MLPClassifier(hidden=(32, 16), epochs=25, seed=1).fit(X, y)


# ---- generator ----
def test_splits_present(data):
    assert set(data) == {"train", "val", "test"}
    assert all(len(v) > 100 for v in data.values())

def test_unseen_family_test_only(data):
    assert UNSEEN_ATTACK_FAMILY not in {s.family for s in data["train"]}
    assert UNSEEN_ATTACK_FAMILY not in {s.family for s in data["val"]}
    assert UNSEEN_ATTACK_FAMILY in {s.family for s in data["test"]}

def test_typists_disjoint(data):
    ids = {k: {s.typist_id for s in v if s.family == "human_typist"}
           for k, v in data.items()}
    assert not ids["train"] & ids["test"]
    assert not ids["train"] & ids["val"]
    assert not ids["val"] & ids["test"]

def test_all_families_in_test(data):
    fams = {s.family for s in data["test"]}
    assert set(ATTACK_FAMILIES) <= fams
    assert set(HARD_NEGATIVE_FAMILIES) <= fams
    assert "human_typist" in fams

def test_labels_match_family(data):
    for s in data["test"]:
        assert s.label == (1 if s.family in ATTACK_FAMILIES else 0)

def test_session_shapes(data):
    for s in data["test"][:50]:
        assert len(s.keys) == len(s.iki_ms) == len(s.hold_ms)
        assert s.iki_ms[0] == 0.0
        assert np.all(s.hold_ms > 0)

def test_deterministic_seed():
    a, b = generate_dataset(3), generate_dataset(3)
    assert session_fingerprint(a["test"][0]) == session_fingerprint(b["test"][0])

def test_different_seed_differs():
    a, b = generate_dataset(3), generate_dataset(4)
    assert session_fingerprint(a["test"][0]) != session_fingerprint(b["test"][0])

def test_profile_deterministic_and_varied():
    rng = np.random.default_rng(0)
    assert make_profile(5, rng).median_iki == make_profile(5, rng).median_iki
    medians = {make_profile(i, rng).median_iki for i in range(20)}
    assert len(medians) > 15

def test_digraph_costs():
    assert digraph_factor("a", "a") > digraph_factor("a", "p")   # repeat slower
    assert digraph_factor("a", "A") > digraph_factor("a", "b")   # shift slower

def test_humans_have_corrections_and_pauses(data):
    humans = [s for s in data["test"] if s.family == "human_typist"]
    assert any("\b" in s.keys for s in humans)
    assert np.median([np.max(s.iki_ms) for s in humans]) > 300

def test_fixed_delay_is_regular(data):
    s = next(s for s in data["test"] if s.family == "fixed_delay")
    assert np.std(s.iki_ms[1:]) < 3.0

def test_paste_burst_is_fast(data):
    s = next(s for s in data["test"] if s.family == "paste_burst")
    assert np.median(s.iki_ms[1:]) < 10

def test_slow_drip_is_slow_and_regular(data):
    s = next(s for s in data["test"] if s.family == "slow_drip")
    assert 250 < np.median(s.iki_ms[1:]) < 600
    assert np.std(s.iki_ms[1:]) < 30

def test_barcode_short_digits(data):
    s = next(s for s in data["test"] if s.family == "barcode_scanner")
    assert len(s) == 14 and s.keys[-1] == "\n"
    assert all(k.isdigit() for k in s.keys[:-1])

def test_password_manager_short_burst(data):
    s = next(s for s in data["test"] if s.family == "password_manager")
    assert len(s) <= 26 and np.median(s.iki_ms[1:]) < 12

def test_accessibility_slow(data):
    s = next(s for s in data["test"] if s.family == "accessibility_switch")
    assert np.median(s.iki_ms[1:]) > 350

def test_gamer_fast_but_paused(data):
    gamers = [s for s in data["test"] if s.family == "fast_gamer"]
    assert np.median([np.median(s.iki_ms[1:]) for s in gamers]) < 120
    assert any(np.max(s.iki_ms) > 250 for s in gamers)


# ---- features ----
def test_feature_shape_and_finite(data):
    for s in data["test"][:30]:
        x = extract_features(s)
        assert x.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(x))

def test_feature_names_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 36

def test_short_session_features():
    s = Session(list("abc"), np.array([0., 10, 12]), np.array([5., 5, 5]), 0, "x", 1)
    assert np.all(np.isfinite(extract_features(s)))

def test_window_design_matrix(data):
    X, y, owners = design_matrix(data["test"][:40], window=24, stride=12)
    assert X.shape[0] == len(y) == len(owners)
    assert X.shape[1] == 36 and set(np.unique(y)) <= {0, 1}

def test_windows_cover_session(data):
    s = next(s for s in data["test"] if len(s) > 60)
    assert len(list(windows([s]))) >= 3


# ---- metrics ----
def test_confusion_known():
    c = M.confusion([1, 1, 0, 0], [1, 0, 1, 0])
    assert c == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}

def test_f1_perfect_and_zero():
    assert M.precision_recall_f1([1, 0], [1, 0])["f1"] == 1.0
    assert M.precision_recall_f1([1, 1], [0, 0])["f1"] == 0.0

def test_roc_auc_perfect_and_random():
    assert M.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert M.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5, abs=0.26)

def test_pr_auc_perfect():
    assert M.pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) > 0.95

def test_recall_at_fpr():
    y = [0] * 100 + [1] * 10
    scores = list(np.linspace(0, 0.4, 100)) + list(np.linspace(0.9, 1.0, 10))
    assert M.recall_at_fpr(y, scores, 0.01) == 1.0

def test_threshold_at_fpr_respects_budget():
    rng = np.random.default_rng(0)
    y = np.array([0] * 200 + [1] * 200)
    scores = np.concatenate([rng.normal(0.2, 0.1, 200), rng.normal(0.8, 0.1, 200)])
    thr, rec = M.threshold_at_fpr(y, scores, 0.01)
    assert M.precision_recall_f1(y, (scores >= thr).astype(int))["fpr"] <= 0.01
    assert rec > 0.8

def test_best_f1_threshold():
    thr, f1 = M.best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert f1 == 1.0 and 0.2 <= thr <= 0.9


# ---- model ----
def test_mlp_probabilities_in_range(trained, data):
    X, y, _ = design_matrix(data["test"][:60])
    p = trained.predict_proba(X)
    assert p.shape == (len(y),) and np.all((p >= 0) & (p <= 1))

def test_mlp_learns_better_than_chance(trained, data):
    X, y, _ = design_matrix(data["test"][:120])
    assert M.roc_auc(y, trained.predict_proba(X)) > 0.75

def test_mlp_history_recorded(trained):
    assert trained.history and trained.history[-1]["train_bce"] > 0

def test_mlp_predict_binary(trained, data):
    X, _, _ = design_matrix(data["test"][:20])
    assert set(np.unique(trained.predict(X))) <= {0, 1}

def test_baseline_rule_flags_paste_not_slow(data):
    paste = next(s for s in data["test"] if s.family == "paste_burst")
    slow = next(s for s in data["test"] if s.family == "slow_drip")
    scores = threshold_rule_scores([paste, slow])
    assert scores[0] >= -np.log(50) > scores[1]


# ---- streaming ----
def test_streaming_scores_monotonic_ends(trained, data):
    s = next(s for s in data["test"] if len(s) > 60)
    scores = StreamingDetector(trained).window_scores(s)
    ends = [e for e, _ in scores]
    assert ends == sorted(ends) and ends[-1] == len(s)
    assert all(0 <= p <= 1 for _, p in scores)

def test_streaming_detect_return_shape(trained, data):
    alarmed, latency, mp = StreamingDetector(trained, threshold=0.5).detect(data["test"][0])
    assert isinstance(alarmed, bool) and 0 <= mp <= 1
    assert latency is None or 0 < latency <= len(data["test"][0])

def test_streaming_short_session(trained, data):
    s = next(s for s in data["test"] if s.family == "barcode_scanner")
    scores = StreamingDetector(trained).window_scores(s)
    assert len(scores) == 1 and scores[0][0] == len(s)

def test_streaming_low_threshold_alarms(trained, data):
    s = next(s for s in data["test"] if s.family == "paste_burst")
    alarmed, latency, _ = StreamingDetector(trained, threshold=0.0).detect(s)
    assert alarmed and latency == 30  # window 24 + one confirming stride of 6
