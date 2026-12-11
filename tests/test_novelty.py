"""Tests for the novelty parts: artifact fix, fair protocol, website detector."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts import run_pipeline
from src import config, data_loader, detector, preprocessing
from src.pipeline import Pipeline
from tests.synthetic_data import make_synthetic_frame


def test_absence_artifact_fix_unifies_spellings():
    df = pd.DataFrame({"mqtt.protoname": ["0", "0.0", "MQTT"], "tcp.len": [0.0, 0.0, 5.0],
                       "Attack_type": ["Normal", "DDoS_UDP", "Normal"]})
    fixed = preprocessing.fix_absence_artifact(df)
    assert fixed["mqtt.protoname"].tolist() == ["0", "0", "MQTT"]
    assert fixed["tcp.len"].tolist() == [0.0, 0.0, 5.0]          # numbers untouched
    assert df["mqtt.protoname"].tolist() == ["0", "0.0", "MQTT"]  # input not modified


def test_artifact_makes_protoname_give_the_label_away():
    raw = make_synthetic_frame()
    for fix in (False, True):
        pre = preprocessing.preprocess(raw, fix_artifact=fix)
        j = pre.feature_names.index("mqtt.protoname")
        normal = pre.class_names.index("Normal")
        codes = pre.categorical_codes["mqtt.protoname"]
        col_normal, col_attack = pre.X[pre.y == normal, j], pre.X[pre.y != normal, j]
        # the scaled value that encodes "0" (absent) in this run
        scaled = (codes["0"] - pre.scaler.mean_[j]) / pre.scaler.scale_[j]
        in_normal = np.isclose(col_normal, scaled).any()
        in_attack = np.isclose(col_attack, scaled).any()
        if fix:
            assert "0.0" not in codes and in_normal and in_attack     # shared: no shortcut
        else:
            assert "0.0" in codes and in_normal and not in_attack     # "0" only in Normal


def test_fair_protocol_keeps_test_rows_real():
    pre = preprocessing.preprocess(make_synthetic_frame())
    n = len(pre.y)
    pipe = Pipeline()
    *_, X_tr, X_te, y_tr, y_te = pipe.balance_and_split(pre, smote_before_split=False)
    assert len(y_te) == round(n * config.TEST_SIZE)
    real_rows = {tuple(r) for r in np.round(pre.X, 10)}
    assert all(tuple(r) in real_rows for r in np.round(X_te, 10))
    assert len(set(np.bincount(y_tr))) == 1                    # training part balanced

    *_, X_tr2, X_te2, y_tr2, y_te2 = pipe.balance_and_split(pre, smote_before_split=True)
    assert len(y_tr2) + len(y_te2) > n                          # synthetic rows in both parts


def test_browser_preprocessing_matches_python():
    raw = make_synthetic_frame()
    pre = preprocessing.preprocess(raw, fix_artifact=True)
    features = detector.export_preprocessing(pre)
    rows = preprocessing._clean_target(raw).reset_index(drop=True)
    X = detector.transform_raw_rows(rows, features)
    assert np.allclose(X, pre.X)


def test_exported_trees_give_lightgbm_probabilities():
    export = detector.build_detector(make_synthetic_frame(), demo_held_out="DDoS_UDP")
    assert set(export["models"]) == {"main", "zero_day_demo"}
    assert export["verification"]["max_difference_vs_lightgbm"] < 1e-6
    demo = export["models"]["zero_day_demo"]
    assert "DDoS_UDP" not in demo["classes"] and demo["held_out"] == "DDoS_UDP"
    assert len(export["models"]["main"]["classes"]) == len(demo["classes"]) + 1
    for m in export["models"].values():
        assert 0.0 < m["threshold"] < 1.0
        assert len(m["trees"]) % len(m["classes"]) == 0
    assert {s["label"] for s in export["samples"]} == set(export["models"]["main"]["classes"])
    # raw sample values keep the original spelling; the fix happens in the browser
    assert all(set(s["values"]) == {f["name"] for f in export["features"]}
               for s in export["samples"])


def test_unknown_text_value_and_blank_number_do_not_crash():
    pre = preprocessing.preprocess(make_synthetic_frame(), fix_artifact=True)
    features = detector.export_preprocessing(pre)
    row = {f["name"]: "" for f in features}
    row["mqtt.protoname"] = "never-seen-before"
    X = detector.transform_raw_rows(pd.DataFrame([row]), features)
    assert np.isfinite(X).all()


def test_pipeline_writes_detector_and_zero_day(synthetic_csv_gz, tmp_path, monkeypatch):
    zd = tmp_path / "zero_day.json"
    zd.write_text(json.dumps({"summary": {"seeds": [1], "complete": True}}))
    monkeypatch.setattr(run_pipeline, "ZERO_DAY_RESULTS", zd)
    monkeypatch.setattr(run_pipeline, "ROOT", tmp_path)
    out = tmp_path / "public" / "results.json"
    code = run_pipeline.main(["--data", str(synthetic_csv_gz), "--output", str(out),
                              "--no-federated", "--no-shap", "--no-calibration"])
    assert code == 0
    results = json.loads(out.read_text())
    det = json.loads((out.parent / "detector.json").read_text())
    assert results["detector"]["models"]["main"]["n_trees"] == len(det["models"]["main"]["trees"])
    assert results["zero_day"]["seeds"] == [1]
    assert results["settings"]["smote_before_split"] == config.SMOTE_BEFORE_SPLIT
    assert results["settings"]["fix_absence_artifact"] == config.FIX_ABSENCE_ARTIFACT


def test_loader_reads_synthetic_gz(synthetic_csv_gz):
    assert len(data_loader.load_raw_dataset(synthetic_csv_gz).columns) == 63
