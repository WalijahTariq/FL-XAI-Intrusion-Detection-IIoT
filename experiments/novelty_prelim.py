"""Preliminary experiments for the novelty: true zero-day (unseen-attack) detection.

The paper claims the hybrid model "improves in zero-day detection", but its
"Zero_Day" class is Ransomware relabelled and present in training, so the model
is never tested on an attack it has not seen. This script measures that.

A. Evaluation protocol
   paper      : SMOTE on the whole dataset, then 80/20 split (test set contains
                synthetic rows interpolated from training rows)
   leak-free  : 80/20 split first, SMOTE on the training part only, test on
                real rows only

B. Leave-one-attack-out (LOAO) zero-day test
   For each attack class c: train on every other class (c removed entirely),
   then show the model all rows of c and measure
     - missed      : predicted "Normal" (the attack goes unnoticed)
     - wrong-attack: predicted as some other attack (alert, wrong type)
     - unknown     : max class probability below a threshold set so that 95% of
                     known test traffic is accepted (open-set rejection)
   plus the false-alarm rate on real Normal test traffic.

XGBoost with the paper's Table I hyperparameters is used throughout (the
hybrid would need ~2x the time; it is planned for the full version).

Usage (from the repository root):
    python experiments/novelty_prelim.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import balancing, config, data_loader, models, preprocessing  # noqa: E402

OUT = ROOT / "experiments" / "results" / "novelty_prelim.json"
KNOWN_ACCEPT_RATE = 0.95  # threshold keeps 95% of known traffic


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": int(len(y_true)),
    }


def protocol_comparison(X, y) -> dict:
    n_real = len(y)

    # Paper protocol: SMOTE everything, then split. imblearn's SMOTE returns the
    # original rows first, then the synthetic ones, so index < n_real == real row.
    log("A1 paper protocol: SMOTE on all data, then split")
    Xb, yb = balancing.apply_smote(X, y)
    idx = np.arange(len(yb))
    tr, te = train_test_split(idx, test_size=config.TEST_SIZE, stratify=yb,
                              random_state=config.RANDOM_STATE)
    t = time.perf_counter()
    m = models.build_xgboost().fit(Xb[tr], yb[tr])
    fit_paper = time.perf_counter() - t
    pred = m.predict(Xb[te])
    real = te < n_real
    paper = {
        "all_test_rows": scores(yb[te], pred),
        "real_test_rows_only": scores(yb[te][real], pred[real]),
        "synthetic_test_rows_only": scores(yb[te][~real], pred[~real]),
        "share_of_test_rows_synthetic": float((~real).mean()),
        "fit_seconds": fit_paper,
    }

    log("A2 leak-free protocol: split first, SMOTE on training rows only")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                          random_state=config.RANDOM_STATE)
    Xs, ys = balancing.apply_smote(Xtr, ytr)
    t = time.perf_counter()
    m2 = models.build_xgboost().fit(Xs, ys)
    fit_free = time.perf_counter() - t
    leak_free = {"real_test_rows": scores(yte, m2.predict(Xte)), "fit_seconds": fit_free}
    return {"paper_protocol": paper, "leak_free_protocol": leak_free}


def loao(X, y, class_names) -> list[dict]:
    normal = class_names.index("Normal")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                          random_state=config.RANDOM_STATE)
    rows = []
    attacks = [i for i in range(len(class_names)) if i != normal]
    for k, c in enumerate(attacks, 1):
        name = class_names[c]
        log(f"B {k}/{len(attacks)} hold out '{name}'")
        keep = ytr != c
        known = np.unique(ytr[keep])                       # original label ids still known
        Xs, ys = balancing.apply_smote(Xtr[keep], np.searchsorted(known, ytr[keep]))
        m = models.build_xgboost().fit(Xs, ys)
        normal_new = int(np.searchsorted(known, normal))

        # Known traffic: real test rows of the other classes
        kmask = yte != c
        pk = m.predict_proba(Xte[kmask])
        msp_known = pk.max(axis=1)
        tau = float(np.quantile(msp_known, 1 - KNOWN_ACCEPT_RATE))
        pred_known = known[pk.argmax(axis=1)]
        accepted = msp_known >= tau
        known_acc_accepted = float((pred_known[accepted] == yte[kmask][accepted]).mean())

        # False alarms on real Normal test traffic
        nmask = yte[kmask] == normal
        normal_alarm_closed = float((pred_known[nmask] != normal).mean())
        normal_alarm_open = float(((pred_known[nmask] != normal) | (msp_known[nmask] < tau)).mean())

        # Unseen attack: every row of class c
        pu = m.predict_proba(X[y == c])
        msp_u = pu.max(axis=1)
        top = pu.argmax(axis=1)
        missed_closed = top == normal_new
        unknown = msp_u < tau
        wrong_names, wrong_counts = np.unique(np.array(class_names)[known[top]], return_counts=True)
        rows.append({
            "held_out": name,
            "n_unseen": int((y == c).sum()),
            "closed_set": {
                "missed_as_normal": float(missed_closed.mean()),
                "alert_raised": float((~missed_closed).mean()),
            },
            "open_set": {
                "threshold": tau,
                "flagged_unknown": float(unknown.mean()),
                "alert_raised": float(((~missed_closed) | unknown).mean()),
                "missed": float((missed_closed & ~unknown).mean()),
            },
            "top_predicted_as": dict(sorted(zip(wrong_names.tolist(), wrong_counts.tolist()),
                                            key=lambda kv: -kv[1])[:3]),
            "known_acc_on_accepted": known_acc_accepted,
            "normal_false_alarm_closed": normal_alarm_closed,
            "normal_false_alarm_open": normal_alarm_open,
        })
        r = rows[-1]
        log(f"   missed(closed)={r['closed_set']['missed_as_normal']:.3f} "
            f"alert(closed)={r['closed_set']['alert_raised']:.3f} "
            f"alert(open)={r['open_set']['alert_raised']:.3f} "
            f"FA normal open={normal_alarm_open:.3f} top={r['top_predicted_as']}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.with_suffix(".partial.json").write_text(json.dumps(rows, indent=2))
    return rows


ABSENT_SPELLINGS = ["0.0", "0"]  # Edge-IIoTset writes an absent field as "0" (normal) or "0.0" (attacks)


def fix_absence_artifact(df):
    """Canonicalise the absent-field spelling so it no longer reveals the label.

    In the raw CSV, normal traffic writes an absent protocol field as "0" and
    attack traffic as "0.0". Text columns that are label-encoded (e.g.
    mqtt.protoname) then separate Normal from attacks perfectly. Mapping both
    spellings to one token removes that shortcut (cf. arXiv:2608.15761).
    """
    import pandas as pd

    df = df.copy()
    for col in df.columns:
        # text columns (pandas 3 uses a dedicated string dtype, so test "not numeric")
        if col != config.ATTACK_TYPE_COLUMN and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("object").replace({"0.0": "0", 0.0: "0", 0: "0"})
    return df


def main() -> int:
    fix = "--fix-artifact" in sys.argv
    global OUT
    if fix:
        OUT = OUT.with_name("novelty_prelim_artifact_fixed.json")
    t0 = time.perf_counter()
    log(f"loading + preprocessing (fix_artifact={fix})")
    raw = data_loader.load_raw_dataset()
    pre = preprocessing.preprocess(fix_absence_artifact(raw) if fix else raw)
    X, y, names = np.asarray(pre.X), np.asarray(pre.y), list(pre.class_names)
    log(f"X={X.shape} classes={names}")

    # Leak check on the label-encoded text columns (where the artifact lives):
    # share of rows whose encoded value only ever occurs in Normal or only in attacks.
    normal = names.index("Normal")
    leak = {}
    for f in pre.report.get("categorical_features", []):
        j = list(pre.feature_names).index(f)
        vals = X[:, j]
        u_n, u_a = set(np.unique(vals[y == normal])), set(np.unique(vals[y != normal]))
        pure = np.isin(vals, list(u_n ^ u_a))          # rows whose value occurs in only one side
        leak[f] = float(pure.mean())
    worst = sorted(leak.items(), key=lambda kv: -kv[1])[:5]
    log(f"top single-feature normal/attack separation: {worst}")

    results = {"classes": names, "xgb_params": config.XGB_PARAMS, "fix_artifact": fix,
               "single_feature_separation_top5": worst,
               "protocol": protocol_comparison(X, y)}
    p = results["protocol"]
    log(f"A paper all={p['paper_protocol']['all_test_rows']['accuracy']:.4f} "
        f"real-only={p['paper_protocol']['real_test_rows_only']['accuracy']:.4f} "
        f"synthetic-only={p['paper_protocol']['synthetic_test_rows_only']['accuracy']:.4f} | "
        f"leak-free={p['leak_free_protocol']['real_test_rows']['accuracy']:.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))

    results["loao"] = loao(X, y, names)
    results["total_seconds"] = time.perf_counter() - t0
    OUT.write_text(json.dumps(results, indent=2))
    log(f"done in {results['total_seconds']:.0f}s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
