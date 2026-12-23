# USB HID Keystroke Injection Detector

Detecting automated USB HID keystroke injection (Rubber-Ducky-style devices
that impersonate a keyboard) from **timing and sequence structure alone** —
inter-key intervals, key hold times, digraph motor costs, pauses and
correction patterns — with a NumPy MLP built from scratch.

> **Synthetic data, defensive use only.** Every keystroke stream in this
> project is simulated. No real keystrokes, credentials, payloads or device
> traces are used, and text content is generic placeholder prose. This is a
> defensive detection research project; it contains no injection payloads,
> no device firmware and nothing for attacking a system.

## Why this is hard

A naive rule ("keys arriving faster than X ms must be a machine") fails in
both directions, and this project is built around those failures:

- **Hard negatives** that look machine-like but are benign: fast gamers,
  password-manager autofill bursts, barcode scanners, and accessibility
  switches (very slow, regular input).
- **Attacks that look human**: randomised-delay mimicry with human-like
  marginal timing, and slow-drip injection slower than many humans.

## Results (synthetic test set, seed 42)

Splits are **disjoint by typist/device instance**, and the
`randomised_mimicry` attack family appears **only in the test set** — the
model never sees it in training or validation. The alarm threshold is chosen
on validation to maximise recall subject to a 1% false-positive budget
(best-F1 thresholding overfit the seen attack families and transferred
poorly to the unseen family in early experiments).

Data: 760 train / 240 validation / 480 test sessions; 4,870 / 1,516 / 3,117
windows of 24 keys; 36 features per window. Full numbers in
[`results/results.json`](results/results.json).

### Session-level (streaming detector, alarm = 2 consecutive windows)

| Metric | MLP detector | Fixed rule: median IKI < 50 ms |
|---|---|---|
| Precision | **0.9842** | 0.7059 |
| Recall | **0.9577** | 0.4615 |
| F1 | **0.9708** | 0.5581 |
| Accuracy | **0.9688** | 0.6042 |
| False positive rate | **0.0182** | 0.2273 |
| PR-AUC (max window score) | **0.9966** | 0.6916 |
| ROC-AUC (max window score) | **0.9962** | 0.5905 |
| Recall @ 1% FPR | **0.8500** | 0.2308 |
| Median detection latency | **30 keys** (mean 36.68, p90 60) | — |

Confusion (480 test sessions): TP 249, FP 4, TN 216, FN 11.

### Per-family session alarm rate

| Family | Label | Alarm rate | Median latency |
|---|---|---|---|
| fixed_delay | attack (seen) | 1.0000 | 30 keys |
| paste_burst | attack (seen) | 1.0000 | 30 keys |
| slow_drip | attack (seen) | 1.0000 | 30 keys |
| randomised_mimicry | attack (**unseen**) | **0.8625** | 48 keys (mean 54.10) |
| human_typist | benign | 0.0250 | — |
| fast_gamer | benign hard negative | 0.0000 | — |
| barcode_scanner | benign hard negative | 0.0000 | — |
| accessibility_switch | benign hard negative | 0.0000 | — |
| password_manager | benign hard negative | 0.0400 | — |

The fixed IKI rule, by contrast, alarms on 100% of barcode scanners and
password-manager bursts and misses 100% of slow-drip and mimicry attacks.

### Window-level (3,117 test windows)

Precision 0.9925, recall 0.8123, F1 0.8934, FPR 0.0103,
PR-AUC 0.9933, ROC-AUC 0.9886, recall @ 1% FPR 0.8108,
recall @ 5% FPR 0.9349. Window recall is lower than session recall because
early windows of a mimicry session are genuinely human-like; the streaming
detector accumulates evidence across windows.

![Timing distributions](docs/images/timing_distributions.png)
![PR and ROC curves](docs/images/pr_roc_curves.png)
![Latency and alarm rate by family](docs/images/latency_by_family.png)

## How it works

```
synthetic generator ──► 24-key windows ──► 36 timing/sequence features
      (src/generator.py)                    (src/features.py)
                                                    │
                              NumPy MLP 64→32 (src/model.py, Adam, dropout,
                              class-weighted BCE, no sklearn/torch)
                                                    │
                     streaming detector (src/streaming.py): sliding windows,
                     alarm after 2 consecutive windows over threshold,
                     latency measured in keys until alarm
```

**Generator** (`src/generator.py`): per-typist profiles (median inter-key
interval 105–290 ms, lognormal spread, hold time, error rate, pause rate,
burstiness); digraph motor costs (same-hand, repeated-key and shift digraphs
are slower); thinking pauses; typo → backspace → retype corrections.
Attack families: fixed-delay, paste-burst, slow-drip, and randomised
mimicry (human-like marginals, only weak digraph dependence, rare pauses,
no corrections). Hard negatives as listed above.

**Features** (`src/features.py`): IKI quantiles/CV/skew, fractions below
20/50 ms and above 300/800 ms, pause rate, hold-time statistics and
hold/IKI ratio, IKI–hold and lag-1 autocorrelation, backspace/space/digit/
upper/enter rates, character and digraph entropy, digraph repeat rate,
longest fast-run fraction, correlation of timing with human digraph motor
cost, after-space and repeat-key IKI ratios, segment burstiness, and window
length (which honestly separates a 13-digit barcode scan from a long paste
burst).

**Model** (`src/model.py`): MLP from scratch in NumPy — standardisation,
64→32 ReLU hidden layers, dropout 0.10, Adam, L2 decay, class-weighted
binary cross-entropy. **Metrics** (`src/metrics.py`): confusion, F1,
PR/ROC AUC, recall at fixed FPR and threshold selection, all from scratch.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_experiment.py   # trains, evaluates, writes results/ + figures (~1 min)
pip install pytest
python -m pytest tests/ -q         # 39 tests
```

## Limitations

- **Synthetic ≠ real.** Timing parameters are plausible, not measured from
  real typists or real injection devices. Real-world performance would need
  consented human data and lab-captured device traces, and would very
  likely be worse — especially against mimicry tuned against the detector.
- The unseen mimicry family is still the weak spot (86.25% session recall,
  48-key median latency vs 30 for seen families): an attacker who models
  digraph costs, pauses and corrections faithfully would be harder still.
- Content is ignored by design (privacy and generality); a production
  system would combine this signal with device-descriptor, OS and
  application context, and would need per-user calibration.
- Short benign bursts (autofill) remain the main false-alarm source among
  hard negatives (4% alarm rate); human typists alarm at 2.5% per session
  at the chosen 1%-window-FPR operating point. The operating point is a
  policy choice, not a universal optimum.
- Window length (24 keys) sets a floor on detection latency; shorter
  windows would alarm sooner with noisier scores.

## Licence

MIT — see [LICENSE](LICENSE).
