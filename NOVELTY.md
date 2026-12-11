# Novelty: honest evaluation and unknown-attack (zero-day) detection

**Student:** Walijah Tariq (232003, BSSE-VII-A)
**Status:** complete (29 November 2026). Preliminary version: 13 November 2026.

## 1. The gap in the paper

The paper (ICECTE 2026) says the hybrid XGB-LGBM model *"improves in zero-day
detection"*, but **never tests it on an attack the model has not seen**. Its
"Zero_Day" class is Ransomware relabelled, and Ransomware is in the training data. The
model also has no way to say "this is new": it must always answer Normal or one of the
attack types it knows.

Two problems in the paper's evaluation were found along the way and are fixed first.

## 2. What was done

| Part | What | Where |
|---|---|---|
| A | Measure how much two leaks inflate the paper's scores | `experiments/zero_day.py` |
| B | Leave-one-attack-out test: hide each of the 12 attacks from training, then show it to the model | `experiments/zero_day.py` |
| C | Add an **"Unknown attack"** answer and compare six ways to decide it | `experiments/zero_day.py` |
| D | Both fixes as switches in the main pipeline (`SMOTE_BEFORE_SPLIT`, `FIX_ABSENCE_ARTIFACT`), with tests | `src/config.py`, `src/pipeline.py`, `src/preprocessing.py`, `tests/test_novelty.py` |
| E | Website: "Zero-day study" view and a **"Detect attacks"** page that classifies a record or a CSV as Normal / attack type / Unknown attack, inside the browser | `src/detector.py`, `frontend/src/` |

**Setup for A–C:** the paper's hybrid XGB-LGBM (Table I hyperparameters, soft voting),
13 classes, 45 features, **3 random seeds (7, 42, 2026)**; results are mean ± standard
deviation over the seeds. Detector thresholds are set on a validation split (10% of the
training rows), never on test rows. Full run: 102 minutes on 2 CPU cores.
Raw results: `experiments/results/zero_day.json`.

## 3. Results

### 3.1 Two leaks make the paper's scores too high

**Leak 1 — SMOTE before the split.** The paper applies SMOTE to the whole dataset, then
splits 80/20, so **50.8% of the test rows are synthetic** and synthetic training rows are
interpolated from test rows. Scoring only the real rows of the paper's test set still gives
94.67 ± 0.07% accuracy, so the inflation comes from the model training on rows built from
the test set, not from easy synthetic test rows. Fair protocol: split first, SMOTE on the
training rows only, test on real rows only.

**Leak 2 — the "0" / "0.0" artifact.** Edge-IIoTset writes an empty protocol field as
`"0"` in normal traffic and as `"0.0"` in attack traffic (also reported in
arXiv:2608.15761). The pipeline label-encodes `mqtt.protoname` as text, so this one
column separates Normal from attacks perfectly (share of rows whose value occurs on only
one side: **1.000**; after the fix **0.008**). Fix: write both spellings as `"0"`.

| Evaluation | Accuracy | Macro-F1 |
|---|---|---|
| **Paper's setup** (SMOTE before split, artifact present) | **94.50 ± 0.12%** | **94.58 ± 0.12%** |
| Fair split only (artifact present) | 93.85 ± 0.10% | 92.90 ± 0.11% |
| Artifact fixed only (SMOTE before split) | 93.77 ± 0.18% | 93.84 ± 0.18% |
| **Honest setup** (fair split + artifact fixed) | **92.95 ± 0.16%** | **92.03 ± 0.18%** |

Removing both leaks costs **1.55 points of accuracy** and **2.56 points of macro-F1**.
Each leak accounts for roughly half. The paper reports 93.71%; our reproduction of its
setup gives 94.50%, and the honest number is 92.95%.

Calibration check (seed 42, honest setup): the paper's isotonic-calibrated hybrid gives
92.99% accuracy vs 92.93% uncalibrated, so the uncalibrated hybrid (5× faster) is used
for the zero-day tests.

### 3.2 The paper's model on attacks it has never seen

Each of the 12 attack types is removed from training; the model is then shown all its
records. **Missed** = the attack is called "Normal", so no alert is raised.

- On average **2.06 ± 0.39%** of unseen-attack records are missed; worst cases:
  **Uploading 11.48%**, **Zero_Day (Ransomware) 4.57%**, **Password 3.92%**.
- The rest raise an alert but **always with a wrong attack type**: an unseen Backdoor is
  called Zero_Day 93% of the time, an unseen DDoS_TCP is called Port_Scanning 83% of
  the time. A security team would be told the wrong thing.
- False alarms on real normal traffic: **2.18 ± 0.10%**.

### 3.3 Adding an "Unknown attack" answer

Six detectors decide when to answer "Unknown attack". Each threshold accepts 95% of
known (validation) traffic, so every detector sends the same ~5% of known traffic for
review and the comparison is fair. Averages over the 12 attacks, mean ± std over seeds:

| Detector | Unseen attacks → "Unknown" | Unseen attacks missed | False alarms on Normal | AUROC |
|---|---|---|---|---|
| Paper's model (no detector) | 0% | 2.06 ± 0.39% | 2.18 ± 0.10% | — |
| Confidence (max probability) | 32.78 ± 0.85% | 0.98 ± 0.25% | 2.27 ± 0.11% | 0.857 |
| Entropy | 32.39 ± 0.34% | 1.02 ± 0.28% | 2.19 ± 0.11% | 0.860 |
| Margin (top-1 minus top-2) | 34.09 ± 0.83% | 1.01 ± 0.33% | 2.52 ± 0.14% | 0.855 |
| Nearest neighbours (5-NN distance) | 41.48 ± 0.32% | 2.00 ± 0.38% | 13.02 ± 0.20% | 0.750 |
| Isolation Forest | 5.51 ± 0.31% | 2.06 ± 0.40% | 21.45 ± 0.81% | 0.513 |
| Confidence + neighbours | 33.08 ± 1.07% | 1.30 ± 0.41% | 7.83 ± 0.09% | — |

**Findings**

1. **The three confidence-based detectors are best and about equal.** They answer
   "Unknown attack" for about a third of unseen-attack records and **halve the missed
   attacks (2.06% → about 1.0%)**, while false alarms on normal traffic barely change
   (2.18% → 2.2–2.5%). The website marks Margin as "best" by a fixed rule (most unseen
   attacks flagged with false alarms within 1 point of the quietest detector); the
   differences between the three are within about 2 points.
2. **Biggest gain: Uploading.** Missed drops from 11.48% to 0.84% (confidence) / 0.53%
   (entropy).
3. **Feature-space detectors are not a good default.** Nearest neighbours flags more
   unseen attacks (41.5%) but raises false alarms on 13% of normal traffic; Isolation
   Forest is no better than chance (AUROC 0.51). Normal traffic in this dataset is varied,
   so "unusual-looking" does not mean "attack".
4. **But they are complementary:** for attacks that look like a known attack, the
   confidence test fails and nearest neighbours works: Port_Scanning 0.4% → 42.9%,
   Vulnerability_scanner 14.4% → 77.6%, DDoS_TCP 13.9% → 75.3% (confidence → neighbours).
5. **Limits.** Some unseen attacks are still mostly given a confident wrong label
   (Backdoor 8%, SQL_injection 13% flagged). Unknown-attack detection reduces, but does
   not remove, the zero-day problem.

### 3.4 The website detector

The "Detect attacks" page runs a smaller LightGBM model (120 rounds, 31 leaves) trained
with the honest setup, with the confidence test as the "Unknown attack" rule (threshold
from a validation split). It reaches about the same accuracy as the full hybrid on real
test rows (92.97% vs 92.93% at seed 42). The trees are exported to
`detector.json` and evaluated in TypeScript; CI checks that the browser gives the same
probabilities as Python (largest difference about 5e-11) before publishing.

A second "zero-day demo" model is trained without DDoS_UDP so a user can see what happens
with a new attack. DDoS_UDP is one of the easy cases (100% flagged in the study above);
the page states this model's own rate.

## 4. How to reproduce

```
python experiments/zero_day.py                    # 3 seeds, about 100 minutes on 2 cores
python experiments/zero_day.py --seeds 42         # one seed, about 35 minutes
python scripts/run_pipeline.py                    # pipeline + website files (results.json, detector.json)
```

To run the main pipeline the honest way, set in `src/config.py`:
`SMOTE_BEFORE_SPLIT = False` and `FIX_ABSENCE_ARTIFACT = True` (defaults keep the paper's
setup, so the reproduction stays comparable).

The preliminary experiment (13 November, XGBoost only, one seed) is kept in
`experiments/novelty_prelim.py` and `experiments/results/novelty_prelim*.json`; its
conclusions agree with the full run.

## 5. Possible future work

- Combine the confidence test and nearest neighbours per attack family instead of a
  single OR rule (finding 4).
- Use the "Unknown attack" records for the paper's suggested *adaptive learning*: send
  them to an analyst, label them, retrain.
- Test on another IIoT dataset to check the findings generalise.

## References

- Paper being reproduced: *A Federated and Explainable Machine Learning Framework for
  Robust Intrusion Detection and Network Security Enhancement in IIoT Environments*,
  ICECTE 2026. https://ieeexplore.ieee.org/document/11429379
- Edge-IIoTset absence-spelling artifact: https://arxiv.org/pdf/2608.15761
