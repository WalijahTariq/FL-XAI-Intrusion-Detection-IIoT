"""Compact attack detector that runs inside the web page (novelty).

The page lets a user enter one network-traffic record (or upload a CSV) and
answers "Normal", the attack type, or "Unknown attack". To do that without a
server, this module:

  1. trains a small LightGBM model with the fair protocol (split first, SMOTE on
     the training rows only) and the "0"/"0.0" artifact fixed,
  2. sets the "Unknown attack" threshold on a validation split so that
     ``config.DETECTOR_KNOWN_ACCEPT_RATE`` of known traffic is accepted,
  3. exports everything the browser needs to repeat the computation exactly:
     the preprocessing (text codes, medians, mean/scale) and every tree.

A second "zero-day demo" model is trained the same way but without one attack
type, so the page can show what happens with an attack the model has never seen.

``predict_exported`` re-implements the browser's computation in Python; the tests
use it to check the exported file gives the same answer as LightGBM itself.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from . import balancing, config, preprocessing

VAL_SIZE = 0.10
FORMAT_VERSION = 1


# --------------------------------------------------------------------------- #
# Model export
# --------------------------------------------------------------------------- #
def _flatten_tree(node: dict, out: dict) -> int:
    """Append a LightGBM tree (nested dict) to flat arrays; return node index.

    Internal nodes have feature >= 0; leaves have feature == -1 and the leaf
    value stored in ``value``.
    """
    i = len(out["feature"])
    out["feature"].append(-1)
    out["threshold"].append(0.0)
    out["left"].append(-1)
    out["right"].append(-1)
    out["value"].append(0.0)
    if "leaf_value" in node:
        out["value"][i] = float(f"{float(node['leaf_value']):.9g}")
        return i
    if node.get("decision_type") != "<=":
        raise ValueError(f"unsupported split type {node.get('decision_type')}")
    if node.get("missing_type") not in ("None", "NaN"):
        raise ValueError(f"unsupported missing type {node.get('missing_type')}")
    out["feature"][i] = int(node["split_feature"])
    out["threshold"][i] = float(node["threshold"])
    out["left"][i] = _flatten_tree(node["left_child"], out)
    out["right"][i] = _flatten_tree(node["right_child"], out)
    return i


def export_lightgbm(model: LGBMClassifier) -> dict:
    dump = model.booster_.dump_model()
    trees = []
    for t in dump["tree_info"]:
        flat = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
        _flatten_tree(t["tree_structure"], flat)
        trees.append(flat)
    return {"num_class": int(dump["num_class"]), "trees": trees}


def _tree_value(tree: dict, x: np.ndarray) -> float:
    i = 0
    feature, threshold, left, right = tree["feature"], tree["threshold"], tree["left"], tree["right"]
    while feature[i] >= 0:
        i = left[i] if x[feature[i]] <= threshold[i] else right[i]
    return tree["value"][i]


def predict_exported(model_json: dict, X: np.ndarray) -> np.ndarray:
    """Class probabilities from an exported model (same steps as the browser)."""
    k = model_json["num_class"]
    out = np.zeros((len(X), k))
    for r, x in enumerate(np.asarray(X, dtype=float)):
        raw = np.zeros(k)
        for j, tree in enumerate(model_json["trees"]):
            raw[j % k] += _tree_value(tree, x)
        e = np.exp(raw - raw.max())
        out[r] = e / e.sum()
    return out


# --------------------------------------------------------------------------- #
# Preprocessing export
# --------------------------------------------------------------------------- #
def export_preprocessing(pre: preprocessing.PreprocessingResult) -> list[dict]:
    """How to turn one raw CSV row into the model's input vector, per feature."""
    mean, scale = pre.scaler.mean_, pre.scaler.scale_
    features = []
    for j, name in enumerate(pre.feature_names):
        spec = {"name": name, "mean": float(mean[j]), "scale": float(scale[j])}
        if name in pre.categorical_codes:
            spec["kind"] = "text"
            spec["codes"] = pre.categorical_codes[name]
        else:
            spec["kind"] = "number"
            spec["median"] = pre.numeric_medians.get(name, 0.0)
        features.append(spec)
    return features


def transform_raw_rows(rows: pd.DataFrame, features: list[dict]) -> np.ndarray:
    """Python version of the browser's preprocessing (artifact fix included)."""
    X = np.zeros((len(rows), len(features)))
    for j, f in enumerate(features):
        col = rows[f["name"]] if f["name"] in rows.columns else pd.Series([None] * len(rows))
        if f["kind"] == "text":
            vals = []
            for v in col:
                missing = v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""
                s = "missing" if missing else str(v).strip()
                if s in config.ABSENT_SPELLINGS:
                    s = "0"
                vals.append(f["codes"].get(s, len(f["codes"])))
            x = np.array(vals, dtype=float)
        else:
            x = pd.to_numeric(col.map(lambda v: v.strip() if isinstance(v, str) else v),
                              errors="coerce").to_numpy(dtype=float)
            x = np.where(np.isnan(x), f["median"], x)
        X[:, j] = (x - f["mean"]) / f["scale"]
    return X


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _fit_one(X, y, class_names, held_out: str | None, seed: int) -> dict:
    """Train on every class except ``held_out``; return model, threshold, scores."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                          random_state=seed)
    Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=VAL_SIZE, stratify=ytr,
                                              random_state=seed)
    h = class_names.index(held_out) if held_out else -1
    known = np.array([i for i in range(len(class_names)) if i != h])
    fmask, vmask, tmask = yfit != h, yval != h, yte != h
    Xs, ys = balancing.apply_smote(Xfit[fmask], np.searchsorted(known, yfit[fmask]),
                                   random_state=seed)
    params = dict(config.DETECTOR_PARAMS, random_state=seed)
    model = LGBMClassifier(**params).fit(Xs, ys)

    msp_val = model.predict_proba(Xval[vmask]).max(axis=1)
    tau = float(np.quantile(msp_val, 1 - config.DETECTOR_KNOWN_ACCEPT_RATE))

    p = model.predict_proba(Xte[tmask])
    pred = known[p.argmax(axis=1)]
    unknown = p.max(axis=1) < tau
    truth = yte[tmask]
    normal = class_names.index("Normal")
    nmask = truth == normal
    evaluation = {
        "test_rows": int(tmask.sum()),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro")),
        "known_sent_to_unknown": float(unknown.mean()),
        "accuracy_on_accepted": float((pred[~unknown] == truth[~unknown]).mean()),
        "normal_false_alarm": float(((pred[nmask] != normal) | unknown[nmask]).mean()),
    }
    if held_out:
        pu = model.predict_proba(X[y == h])
        said = known[pu.argmax(axis=1)]
        evaluation["held_out_rows"] = int((y == h).sum())
        evaluation["held_out_flagged_unknown"] = float((pu.max(axis=1) < tau).mean())
        evaluation["held_out_missed"] = float(((said == normal) & (pu.max(axis=1) >= tau)).mean())
    return {"model": model, "known": known, "threshold": tau, "evaluation": evaluation}


def _samples(raw: pd.DataFrame, labels: pd.Series, feature_names, per_class: int, seed: int,
             classes: list[str]) -> list[dict]:
    out = []
    for c in classes:
        idx = labels.index[labels == c]
        if len(idx) == 0:
            continue
        pick = pd.Series(idx).sample(min(per_class, len(idx)), random_state=seed)
        for n, i in enumerate(pick, 1):
            row = raw.loc[i]
            values = {}
            for f in feature_names:
                v = row.get(f)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    values[f] = ""
                elif isinstance(v, (np.integer, int)):
                    values[f] = int(v)
                elif isinstance(v, (np.floating, float)):
                    values[f] = float(v)
                else:
                    values[f] = str(v)
            out.append({"label": c, "name": f"{c} #{n}", "values": values})
    return out


def build_detector(raw: pd.DataFrame, seed: int = config.RANDOM_STATE,
                   demo_held_out: str | None = None) -> dict:
    """Train the website detector(s) and return the JSON-ready export."""
    pre = preprocessing.preprocess(raw, fix_artifact=True)
    X, y = np.asarray(pre.X), np.asarray(pre.y)
    names = list(pre.class_names)
    features = export_preprocessing(pre)

    # Raw rows aligned with X (preprocess drops classes, then keeps order).
    cleaned = preprocessing._clean_target(raw)
    labels = cleaned[config.ATTACK_TYPE_COLUMN].reset_index(drop=True)
    cleaned = cleaned.reset_index(drop=True)

    # Sample rows come from the test split only, so the page never shows a row
    # the model was trained on.
    _, idx_te = train_test_split(np.arange(len(y)), test_size=config.TEST_SIZE,
                                      stratify=y, random_state=seed)
    test_labels = labels.iloc[idx_te]

    models_out = {}
    main = _fit_one(X, y, names, None, seed)
    models_out["main"] = {
        "title": "Detector (all attack types known)",
        "held_out": None,
        "classes": [names[i] for i in main["known"]],
        "threshold": main["threshold"],
        "evaluation": main["evaluation"],
        **export_lightgbm(main["model"]),
    }
    if demo_held_out and demo_held_out in names:
        demo = _fit_one(X, y, names, demo_held_out, seed)
        models_out["zero_day_demo"] = {
            "title": f"Zero-day demo (never saw {demo_held_out})",
            "held_out": demo_held_out,
            "classes": [names[i] for i in demo["known"]],
            "threshold": demo["threshold"],
            "evaluation": demo["evaluation"],
            **export_lightgbm(demo["model"]),
        }

    samples = _samples(cleaned.loc[idx_te], test_labels, pre.feature_names,
                       config.DETECTOR_SAMPLES_PER_CLASS, seed, names)

    # Reference answers so the TypeScript code can be checked against Python.
    check_rows = pd.DataFrame([s["values"] for s in samples])
    Xc = transform_raw_rows(check_rows, features)
    verification = {
        k: predict_exported(m, Xc).round(10).tolist() for k, m in models_out.items()
    }
    lgbm_direct = main["model"].predict_proba(Xc)
    max_diff = float(np.abs(lgbm_direct - np.array(verification["main"])).max())

    return {
        "format_version": FORMAT_VERSION,
        "description": ("LightGBM trained with the fair protocol (split first, SMOTE on "
                        "training rows only) and the '0'/'0.0' artifact fixed. A record is "
                        "'Unknown attack' when the highest class probability is below the "
                        "threshold, which accepts "
                        f"{config.DETECTOR_KNOWN_ACCEPT_RATE:.0%} of known validation traffic."),
        "params": config.DETECTOR_PARAMS,
        "known_accept_rate": config.DETECTOR_KNOWN_ACCEPT_RATE,
        "absent_spellings": config.ABSENT_SPELLINGS,
        "features": features,
        "models": models_out,
        "samples": samples,
        "verification": {"probabilities": verification,
                         "max_difference_vs_lightgbm": max_diff},
    }


def summary(export: dict) -> dict:
    """Small part of the export that goes into results.json."""
    return {
        "n_features": len(export["features"]),
        "known_accept_rate": export["known_accept_rate"],
        "models": {
            k: {"title": m["title"], "held_out": m["held_out"], "threshold": m["threshold"],
                "n_trees": len(m["trees"]), "evaluation": m["evaluation"]}
            for k, m in export["models"].items()
        },
        "verification_max_difference": export["verification"]["max_difference_vs_lightgbm"],
    }
