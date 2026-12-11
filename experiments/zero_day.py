"""Novelty experiments: honest evaluation and true zero-day (unseen-attack) detection.

Full version of ``novelty_prelim.py``: the paper's hybrid XGB-LGBM model, several
random seeds, the threshold chosen on a validation split (never on test rows),
and six unknown-attack detectors compared.

A. Evaluation protocol x absence artifact (hybrid model, every seed)
   paper protocol : SMOTE on the whole dataset, then the 80/20 split
   fair protocol  : 80/20 split first, SMOTE on the training part only,
                    test on real rows only
   each with the "0"/"0.0" artifact present (paper) and fixed

B. Leave-one-attack-out (LOAO) zero-day test (fair protocol, artifact fixed)
   For each attack class c: remove c from training entirely, train the hybrid,
   then show it every row of c. Unknown-attack detectors give each row a
   "novelty score"; a row is reported "Unknown attack" when its score is above
   a threshold that accepts 95% of known validation traffic.

   Detectors (higher score = more likely new):
     msp       1 - highest class probability (baseline from the preliminary run)
     entropy   entropy of the class probabilities
     margin    1 - (best - second best probability)
     knn       mean distance to the 5 nearest known training rows
     iforest   Isolation Forest trained on known training rows
     msp+knn   unknown if either msp or knn says so (each at 97.5%, so about
               95% of known traffic is still accepted in total)

C. Calibration check: the paper's calibrated hybrid under the fair protocol
   (first seed only, it is 5x slower).

Results go to experiments/results/zero_day.json (resumable: finished folds are
kept if the run is interrupted). The website reads the "summary" part.

Usage (from the repository root):
    python experiments/zero_day.py                    # 3 seeds, ~80 min on 2 cores
    python experiments/zero_day.py --seeds 42         # one seed, ~25 min
    python experiments/zero_day.py --summarise-only   # rebuild the summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src import balancing, config, data_loader, models, preprocessing  # noqa: E402

OUT = ROOT / "experiments" / "results" / "zero_day.json"
DEFAULT_SEEDS = [42, 7, 2026]
VAL_SIZE = 0.10          # share of training rows kept aside to set thresholds
KNN_K = 5
KNN_REFERENCE_ROWS = 20_000
DETECTORS = ["msp", "entropy", "margin", "knn", "iforest", "msp+knn"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": int(len(y_true)),
    }


def hybrid(seed: int) -> models.SoftVotingEnsemble:
    return models.build_hybrid(models.build_xgboost({"random_state": seed}),
                               models.build_lightgbm({"random_state": seed}))


# --------------------------------------------------------------------------- #
# A. protocol comparison
# --------------------------------------------------------------------------- #
def protocol_runs(X, y, seed: int) -> dict:
    n_real = len(y)
    # imblearn's SMOTE returns the original rows first, then the synthetic ones.
    Xb, yb = balancing.apply_smote(X, y, random_state=seed)
    idx = np.arange(len(yb))
    tr, te = train_test_split(idx, test_size=config.TEST_SIZE, stratify=yb, random_state=seed)
    pred = hybrid(seed).fit(Xb[tr], yb[tr]).predict(Xb[te])
    real = te < n_real
    paper = {
        "all_test_rows": scores(yb[te], pred),
        "real_test_rows_only": scores(yb[te][real], pred[real]),
        "share_of_test_rows_synthetic": float((~real).mean()),
    }
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                          random_state=seed)
    Xs, ys = balancing.apply_smote(Xtr, ytr, random_state=seed)
    fair = {"real_test_rows": scores(yte, hybrid(seed).fit(Xs, ys).predict(Xte))}
    return {"paper_protocol": paper, "fair_protocol": fair}


# --------------------------------------------------------------------------- #
# B. leave-one-attack-out
# --------------------------------------------------------------------------- #
def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1)


def _margin(p):
    s = np.sort(p, axis=1)
    return 1 - (s[:, -1] - s[:, -2])


def loao_fold(X, y, class_names, seed, c, split) -> dict:
    Xfit, yfit, Xval, yval, Xte, yte = split
    normal = class_names.index("Normal")
    keep = yfit != c
    known = np.unique(yfit[keep])                     # original ids still known
    Xk, yk = Xfit[keep], yfit[keep]
    Xs, ys = balancing.apply_smote(Xk, np.searchsorted(known, yk), random_state=seed)
    t = time.perf_counter()
    model = hybrid(seed).fit(Xs, ys)
    fit_s = time.perf_counter() - t

    vmask, tmask = yval != c, yte != c
    sets = {"val": Xval[vmask], "test": Xte[tmask], "unseen": X[y == c]}
    proba = {k: model.predict_proba(v) for k, v in sets.items()}

    # feature-space detectors, fitted on real (not SMOTE) known training rows
    rng = np.random.default_rng(seed)
    ref = Xk[rng.choice(len(Xk), size=min(KNN_REFERENCE_ROWS, len(Xk)), replace=False)]
    nn = NearestNeighbors(n_neighbors=KNN_K).fit(ref)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(ref)
    raw = {}
    for k, v in sets.items():
        p = proba[k]
        raw[k] = {
            "msp": 1 - p.max(axis=1),
            "entropy": _entropy(p),
            "margin": _margin(p),
            "knn": nn.kneighbors(v)[0].mean(axis=1),
            "iforest": -iso.score_samples(v),
        }

    accept = config.DETECTOR_KNOWN_ACCEPT_RATE
    flags, taus = {k: {} for k in sets}, {}
    for d in ["msp", "entropy", "margin", "knn", "iforest"]:
        taus[d] = float(np.quantile(raw["val"][d], accept))
        for k in sets:
            flags[k][d] = raw[k][d] > taus[d]
    half = 1 - (1 - accept) / 2
    t_msp, t_knn = (float(np.quantile(raw["val"][d], half)) for d in ("msp", "knn"))
    taus["msp+knn"] = {"msp": t_msp, "knn": t_knn}
    for k in sets:
        flags[k]["msp+knn"] = (raw[k]["msp"] > t_msp) | (raw[k]["knn"] > t_knn)

    normal_new = int(np.searchsorted(known, normal))
    pred = {k: known[proba[k].argmax(axis=1)] for k in sets}
    said_normal_unseen = proba["unseen"].argmax(axis=1) == normal_new
    yk_test = yte[tmask]
    nmask = yk_test == normal
    names = np.array(class_names)
    top_names, top_counts = np.unique(names[pred["unseen"]], return_counts=True)

    det = {}
    for d in DETECTORS:
        fu, ft = flags["unseen"][d], flags["test"][d]
        if d == "msp+knn":
            auroc = None
        else:
            s_known, s_unseen = raw["test"][d], raw["unseen"][d]
            auroc = float(roc_auc_score(np.r_[np.zeros(len(s_known)), np.ones(len(s_unseen))],
                                        np.r_[s_known, s_unseen]))
        det[d] = {
            "auroc": auroc,
            "flagged_unknown": float(fu.mean()),
            "missed": float((said_normal_unseen & ~fu).mean()),
            "known_test_sent_to_unknown": float(ft.mean()),
            "normal_false_alarm": float(((pred["test"][nmask] != normal) | ft[nmask]).mean()),
            "known_accuracy_on_accepted": float((pred["test"][~ft] == yk_test[~ft]).mean()),
        }
    return {
        "seed": seed,
        "held_out": class_names[c],
        "n_unseen": int((y == c).sum()),
        "fit_seconds": fit_s,
        "known_test": scores(yk_test, pred["test"]),
        "closed_set": {
            "missed_as_normal": float(said_normal_unseen.mean()),
            "normal_false_alarm": float((pred["test"][nmask] != normal).mean()),
        },
        "top_predicted_as": dict(sorted(zip(top_names.tolist(), top_counts.tolist()),
                                        key=lambda kv: -kv[1])[:3]),
        "thresholds": taus,
        "detectors": det,
    }


# --------------------------------------------------------------------------- #
# summary (what the website shows)
# --------------------------------------------------------------------------- #
def _ms(values) -> dict | None:
    """Mean, standard deviation and count; None when there is nothing to average."""
    a = np.array([v for v in values if v is not None], dtype=float)
    if len(a) == 0:
        return None
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "n": int(len(a))}


def summarise(res: dict) -> dict:
    folds = res.get("loao", [])
    seeds = sorted({f["seed"] for f in folds})
    attacks = sorted({f["held_out"] for f in folds})
    prot = res.get("protocol", {})

    protocol = {}
    for art in ("artifact_present", "artifact_fixed"):
        runs = [prot[s][art] for s in prot if art in prot[s]]
        if runs:
            protocol[art] = {
                "paper_protocol": {m: _ms([r["paper_protocol"]["all_test_rows"][m] for r in runs])
                                   for m in ("accuracy", "macro_f1")},
                "paper_protocol_real_rows": {
                    m: _ms([r["paper_protocol"]["real_test_rows_only"][m] for r in runs])
                    for m in ("accuracy", "macro_f1")},
                "fair_protocol": {m: _ms([r["fair_protocol"]["real_test_rows"][m] for r in runs])
                                  for m in ("accuracy", "macro_f1")},
                "share_of_test_rows_synthetic": _ms(
                    [r["paper_protocol"]["share_of_test_rows_synthetic"] for r in runs]),
            }

    per_attack = []
    for a in attacks:
        fs = [f for f in folds if f["held_out"] == a]
        top = {}
        for f in fs:
            for k, v in f["top_predicted_as"].items():
                top[k] = top.get(k, 0) + v
        total = sum(top.values()) or 1
        per_attack.append({
            "held_out": a,
            "n_unseen": fs[0]["n_unseen"],
            "missed_closed": _ms([f["closed_set"]["missed_as_normal"] for f in fs]),
            "most_often_called": max(top, key=top.get),
            "most_often_called_share": top[max(top, key=top.get)] / total,
            "detectors": {d: {m: _ms([f["detectors"][d][m] for f in fs])
                              for m in ("flagged_unknown", "missed", "auroc")}
                          for d in DETECTORS},
        })

    per_detector = {}
    for d in DETECTORS:
        # average over attacks per seed first, then mean/std over seeds
        def by_seed(metric):
            out = []
            for s in seeds:
                vals = [f["detectors"][d][metric] for f in folds if f["seed"] == s]
                vals = [v for v in vals if v is not None]
                if vals:
                    out.append(float(np.mean(vals)))
            return _ms(out) if out else None
        per_detector[d] = {m: by_seed(m) for m in
                           ("auroc", "flagged_unknown", "missed", "known_test_sent_to_unknown",
                            "normal_false_alarm", "known_accuracy_on_accepted")}

    closed = {
        "missed_as_normal": _ms([np.mean([f["closed_set"]["missed_as_normal"]
                                          for f in folds if f["seed"] == s]) for s in seeds]),
        "normal_false_alarm": _ms([np.mean([f["closed_set"]["normal_false_alarm"]
                                            for f in folds if f["seed"] == s]) for s in seeds]),
    }
    complete = bool(folds) and len(folds) == len(seeds) * len(attacks)
    return {
        "seeds": seeds,
        "complete": complete,
        "model": "Hybrid XGB-LGBM (paper Table I hyperparameters, soft voting)",
        "known_accept_rate": config.DETECTOR_KNOWN_ACCEPT_RATE,
        "protocol": protocol,
        "calibration_check": res.get("calibration_check"),
        "closed_set": closed,
        "per_detector": per_detector,
        "per_attack": per_attack,
    }


# --------------------------------------------------------------------------- #
def save(res: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res["summary"] = summarise(res) if res.get("loao") else None
    OUT.write_text(json.dumps(res, indent=2, allow_nan=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--skip-protocol", action="store_true")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args(argv)

    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if args.summarise_only:
        save(res)
        log(f"summary rebuilt -> {OUT}")
        return 0
    res.setdefault("protocol", {})
    res.setdefault("loao", [])
    res["config"] = {"xgb_params": config.XGB_PARAMS, "lgbm_params": config.LGBM_PARAMS,
                     "val_size": VAL_SIZE, "knn_k": KNN_K,
                     "knn_reference_rows": KNN_REFERENCE_ROWS,
                     "known_accept_rate": config.DETECTOR_KNOWN_ACCEPT_RATE}
    t0 = time.perf_counter()

    raw = data_loader.load_raw_dataset()
    pre_fix = preprocessing.preprocess(raw, fix_artifact=True)
    X, y = np.asarray(pre_fix.X), np.asarray(pre_fix.y)
    names = list(pre_fix.class_names)
    res["classes"] = names
    log(f"data {X.shape}, {len(names)} classes, seeds {args.seeds}")

    if not args.skip_protocol:
        pre_raw = preprocessing.preprocess(raw, fix_artifact=False)
        Xr, yr = np.asarray(pre_raw.X), np.asarray(pre_raw.y)
        for s in args.seeds:
            entry = res["protocol"].setdefault(str(s), {})
            for art, (XX, yy) in (("artifact_present", (Xr, yr)), ("artifact_fixed", (X, y))):
                if art in entry:
                    continue
                log(f"A seed {s} {art}")
                entry[art] = protocol_runs(XX, yy, s)
                p = entry[art]
                log(f"   paper={p['paper_protocol']['all_test_rows']['accuracy']:.4f} "
                    f"fair={p['fair_protocol']['real_test_rows']['accuracy']:.4f}")
                save(res)

    attacks = [i for i in range(len(names)) if names[i] != "Normal"]
    for s in args.seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=s)
        Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=VAL_SIZE, stratify=ytr,
                                                  random_state=s)
        split = (Xfit, yfit, Xval, yval, Xte, yte)
        for k, c in enumerate(attacks, 1):
            if any(f["seed"] == s and f["held_out"] == names[c] for f in res["loao"]):
                continue
            log(f"B seed {s} {k}/{len(attacks)} hold out {names[c]}")
            f = loao_fold(X, y, names, s, c, split)
            res["loao"].append(f)
            d = f["detectors"]
            log(f"   closed missed={f['closed_set']['missed_as_normal']:.3f} | flagged "
                + " ".join(f"{n}={d[n]['flagged_unknown']:.2f}" for n in DETECTORS))
            save(res)

    if not args.skip_calibration and not res.get("calibration_check"):
        s = args.seeds[0]
        log(f"C calibrated hybrid, fair protocol, artifact fixed, seed {s}")
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=s)
        Xs, ys = balancing.apply_smote(Xtr, ytr, random_state=s)
        cal = models.calibrate(hybrid(s), Xs, ys, cv=config.CALIBRATION_CV)
        unc = hybrid(s).fit(Xs, ys)
        res["calibration_check"] = {
            "seed": s,
            "calibrated": scores(yte, cal.predict(Xte)),
            "uncalibrated": scores(yte, unc.predict(Xte)),
        }
        save(res)

    res["total_seconds_last_run"] = time.perf_counter() - t0
    save(res)
    log(f"done in {res['total_seconds_last_run']:.0f}s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
