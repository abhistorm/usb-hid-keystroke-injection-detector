"""Train + evaluate the detector; write results/results.json and 3 figures.
All data are synthetic. Run: python scripts/run_experiment.py"""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generator import generate_dataset, ATTACK_FAMILIES, HARD_NEGATIVE_FAMILIES
from src.features import design_matrix, FEATURE_NAMES
from src.model import MLPClassifier, threshold_rule_scores
from src.streaming import StreamingDetector
from src import metrics as M

WINDOW, STRIDE = 24, 12


def family_breakdown(sessions, pred):
    out = {}
    for fam in sorted({s.family for s in sessions}):
        idx = [i for i, s in enumerate(sessions) if s.family == fam]
        rate = float(np.mean([pred[i] for i in idx]))
        out[fam] = {"n_sessions": len(idx),
                    "alarm_rate": round(rate, 4),
                    "label": int(sessions[idx[0]].label)}
    return out


def main():
    data = generate_dataset(seed=42)
    Xtr, ytr, _ = design_matrix(data["train"], WINDOW, STRIDE)
    Xva, yva, _ = design_matrix(data["val"], WINDOW, STRIDE)
    Xte, yte, owners_te = design_matrix(data["test"], WINDOW, STRIDE)
    print(f"windows train={len(ytr)} val={len(yva)} test={len(yte)} "
          f"features={Xtr.shape[1]}")
    print({k: len(v) for k, v in data.items()})

    model = MLPClassifier(hidden=(64, 32), epochs=140, seed=7).fit(Xtr, ytr)
    print("train history:", model.history)

    # Threshold chosen on validation windows only.
    val_scores = model.predict_proba(Xva)
    # Fixed false-alarm budget on validation (not best-F1, which overfits
    # to the seen attack families and transfers poorly to unseen ones).
    thr, val_recall = M.threshold_at_fpr(yva, val_scores, target_fpr=0.01)
    val_f1 = M.precision_recall_f1(yva, (val_scores >= thr).astype(int))["f1"]
    print(f"val threshold={thr:.6f} (FPR<=1%) val recall={val_recall:.4f} val F1={val_f1:.4f}")

    # Window-level test metrics.
    te_scores = model.predict_proba(Xte)
    te_pred = (te_scores >= thr).astype(int)
    window_metrics = M.precision_recall_f1(yte, te_pred)
    window_metrics.update({
        "pr_auc": M.pr_auc(yte, te_scores), "roc_auc": M.roc_auc(yte, te_scores),
        "recall_at_fpr_1pct": M.recall_at_fpr(yte, te_scores, 0.01),
        "recall_at_fpr_5pct": M.recall_at_fpr(yte, te_scores, 0.05),
        "threshold_from_val": thr, "threshold_rule": "max val recall s.t. val FPR <= 1%", "n_windows": int(len(yte)),
    })

    # Session-level via streaming detector (alarm = 2 consecutive windows).
    det = StreamingDetector(model, threshold=thr, window=WINDOW, stride=6, confirm=2)
    test = data["test"]
    alarms, latencies, maxp = [], [], []
    per_family_lat = defaultdict(list); per_family_det = defaultdict(list)
    for s in test:
        alarmed, latency, mp = det.detect(s)
        alarms.append(int(alarmed)); maxp.append(mp)
        if s.label == 1:
            per_family_det[s.family].append(int(alarmed))
            if latency is not None:
                per_family_lat[s.family].append(latency)
                latencies.append(latency)
    y_sess = np.array([s.label for s in test]); alarms = np.array(alarms)
    session_metrics = M.precision_recall_f1(y_sess, alarms)
    session_metrics.update({
        "pr_auc_max_window": M.pr_auc(y_sess, np.array(maxp)),
        "roc_auc_max_window": M.roc_auc(y_sess, np.array(maxp)),
        "recall_at_fpr_1pct_max_window": M.recall_at_fpr(y_sess, np.array(maxp), 0.01),
        "n_sessions": int(len(test)),
        "median_detection_latency_keys": float(np.median(latencies)) if latencies else None,
        "mean_detection_latency_keys": float(np.mean(latencies)) if latencies else None,
        "p90_detection_latency_keys": float(np.percentile(latencies, 90)) if latencies else None,
    })
    per_family = family_breakdown(test, alarms)
    latency_by_family = {}
    for fam in ATTACK_FAMILIES:
        lat = per_family_lat.get(fam, [])
        latency_by_family[fam] = {
            "detection_rate": round(float(np.mean(per_family_det[fam])), 4) if per_family_det[fam] else 0.0,
            "n": len(per_family_det[fam]),
            "median_latency_keys": float(np.median(lat)) if lat else None,
            "mean_latency_keys": round(float(np.mean(lat)), 2) if lat else None,
        }

    # Baseline: fixed median-IKI < 50 ms rule, session level.
    base_scores = threshold_rule_scores(test)
    base_pred = (base_scores >= -np.log(50)).astype(int)
    baseline = M.precision_recall_f1(y_sess, base_pred)
    baseline.update({"rule": "median inter-key interval < 50 ms",
                     "pr_auc": M.pr_auc(y_sess, base_scores),
                     "roc_auc": M.roc_auc(y_sess, base_scores),
                     "recall_at_fpr_1pct": M.recall_at_fpr(y_sess, base_scores, 0.01),
                     "per_family_alarm_rate": family_breakdown(test, base_pred)})

    results = {
        "data": "fully synthetic; no real keystrokes, credentials or payloads",
        "split": "disjoint typist/device ids per split; randomised_mimicry attack family is test-only (unseen)",
        "counts": {k: {"sessions": len(v),
                       "attack_sessions": int(sum(s.label for s in v)),
                       "benign_sessions": int(sum(1 - s.label for s in v))}
                   for k, v in data.items()},
        "window": {"size_keys": WINDOW, "train_stride": STRIDE,
                   "train_windows": int(len(ytr)), "val_windows": int(len(yva)),
                   "test_windows": int(len(yte)), "n_features": int(Xtr.shape[1]),
                   "feature_names": FEATURE_NAMES},
        "model": "NumPy MLP 64-32 ReLU, Adam, class-weighted BCE, dropout 0.10",
        "train_history": model.history,
        "window_level_test": {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in window_metrics.items()},
        "session_level_test_streaming": {k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in session_metrics.items()},
        "per_family_session_alarm_rate": per_family,
        "latency_by_attack_family": latency_by_family,
        "baseline_fixed_iki_rule": {k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in baseline.items()},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    # ---- Figures from actual run data ----
    img = ROOT / "docs" / "images"; img.mkdir(parents=True, exist_ok=True)
    # 1. Timing distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = [("human_typist", "Human typists"), ("fast_gamer", "Fast gamers (hard neg.)"),
              ("password_manager", "Password mgr (hard neg.)"),
              ("barcode_scanner", "Barcode (hard neg.)"),
              ("accessibility_switch", "Accessibility (hard neg.)"),
              ("fixed_delay", "Fixed-delay attack"), ("randomised_mimicry", "Mimicry attack (unseen)"),
              ("slow_drip", "Slow-drip attack"), ("paste_burst", "Paste-burst attack")]
    for fam, label in groups:
        vals = np.concatenate([s.iki_ms[1:] for s in test if s.family == fam])
        axes[0].hist(np.log10(np.clip(vals, 0.5, None)), bins=45, histtype="step",
                     linewidth=1.4, label=label)
    axes[0].set_xlabel("log10 inter-key interval (ms)"); axes[0].set_ylabel("count")
    axes[0].set_title("Inter-key timing by family (synthetic test set)")
    axes[0].legend(fontsize=7)
    for fam, label in groups:
        vals = np.concatenate([s.hold_ms for s in test if s.family == fam])
        axes[1].hist(np.log10(np.clip(vals, 0.5, None)), bins=45, histtype="step",
                     linewidth=1.4, label=label)
    axes[1].set_xlabel("log10 key hold time (ms)"); axes[1].set_ylabel("count")
    axes[1].set_title("Key hold time by family")
    fig.tight_layout(); fig.savefig(img / "timing_distributions.png", dpi=150); plt.close(fig)

    # 2. PR + ROC (window level, test)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    r, p = M.pr_points(yte, te_scores)
    axes[0].plot(r, p, lw=2); axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision")
    axes[0].set_title(f"Precision-Recall (window, PR-AUC={window_metrics['pr_auc']:.3f})")
    axes[0].grid(alpha=0.3); axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
    fpr, tpr = M.roc_points(yte, te_scores)
    axes[1].plot(fpr, tpr, lw=2, label=f"MLP ROC-AUC={window_metrics['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="grey")
    axes[1].set_xlabel("false positive rate"); axes[1].set_ylabel("true positive rate")
    axes[1].set_title("ROC (window level, test)"); axes[1].grid(alpha=0.3); axes[1].legend()
    fig.tight_layout(); fig.savefig(img / "pr_roc_curves.png", dpi=150); plt.close(fig)

    # 3. Latency + detection by attack family
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fams = [f for f in ATTACK_FAMILIES if per_family_lat.get(f)]
    axes[0].boxplot([per_family_lat[f] for f in fams],
                    labels=[f.replace("_", "\n") for f in fams])
    axes[0].set_ylabel("keys until alarm"); axes[0].set_title("Detection latency by attack family")
    axes[0].grid(alpha=0.3, axis="y")
    all_fams = list(per_family.keys())
    rates = [per_family[f]["alarm_rate"] for f in all_fams]
    colours = ["#c0392b" if per_family[f]["label"] == 1 else "#2471a3" for f in all_fams]
    axes[1].barh([f.replace("_", " ") for f in all_fams], rates, color=colours)
    axes[1].set_xlabel("session alarm rate"); axes[1].set_xlim(0, 1.02)
    axes[1].set_title("Alarm rate by family (red=attack, blue=benign)")
    for i, v in enumerate(rates):
        axes[1].text(min(v + 0.02, 0.95), i, f"{v:.2f}", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(img / "latency_by_family.png", dpi=150); plt.close(fig)
    print("figures:", sorted(p.name for p in img.glob("*.png")))


if __name__ == "__main__":
    main()
