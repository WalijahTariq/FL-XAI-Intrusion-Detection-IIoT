"""Tests for the Python ML inference service (ml-service/app.py) and its detector (ml-service/detector_core.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src import detector
from tests.synthetic_data import make_synthetic_frame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml-service"))
import app as backend_app  # noqa: E402
from detector_core import Detector  # noqa: E402


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    exp = detector.build_detector(make_synthetic_frame(), demo_held_out="DDoS_UDP")
    path = tmp_path_factory.mktemp("model") / "detector.json"
    path.write_text(json.dumps(exp))
    return exp, path


@pytest.fixture()
def client(export):
    _, path = export
    return backend_app.create_app(path).test_client()


def test_backend_detector_matches_python(export):
    exp, path = export
    det = Detector.from_file(path)
    for key, model in exp["models"].items():
        expected = exp["verification"]["probabilities"][key]
        for i, s in enumerate(exp["samples"]):
            p = det.predict_proba(key, det.transform(s["values"]))
            assert max(abs(a - b) for a, b in zip(p, expected[i])) < 1e-9


def test_health_and_model(client, export):
    exp, _ = export
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok"
    assert set(r.json["models"]) == set(exp["models"])
    info = client.get("/api/model").json
    assert info["models"]["zero_day_demo"]["held_out"] == "DDoS_UDP"


def test_detect_one_and_many(client, export):
    exp, _ = export
    one = client.post("/api/detect", json={"record": exp["samples"][0]["values"]})
    assert one.status_code == 200 and one.json["count"] == 1
    v = one.json["results"][0]
    assert v["kind"] in {"normal", "attack", "unknown"}
    assert abs(sum(r["p"] for r in v["ranking"]) - 1) < 1e-9

    records = [s["values"] for s in exp["samples"]]
    many = client.post("/api/detect", json={"records": records, "model": "zero_day_demo"})
    assert many.status_code == 200 and many.json["count"] == len(records)
    assert all(r["predicted_class"] != "DDoS_UDP" for r in many.json["results"])


def test_detect_accepts_text_values_and_blanks(client, export):
    exp, _ = export
    record = {f["name"]: "" for f in exp["features"]}
    record["mqtt.protoname"] = "something new"
    assert client.post("/api/detect", json={"record": record}).status_code == 200


@pytest.mark.parametrize("body,code", [
    ({"nothing": 1}, 400),
    ({"records": "not a list"}, 400),
    ({"records": []}, 400),
    ({"record": {}, "model": "missing"}, 400),
])
def test_bad_requests(client, body, code):
    assert client.post("/api/detect", json=body).status_code == code


def test_cors_allows_only_the_website(client, export):
    exp, _ = export
    rec = {"record": exp["samples"][0]["values"]}
    ok = client.post("/api/detect", json=rec, headers={"Origin": "http://localhost:8080"})
    assert ok.headers.get("Access-Control-Allow-Origin") == "http://localhost:8080"
    other = client.post("/api/detect", json=rec, headers={"Origin": "http://evil.example"})
    assert "Access-Control-Allow-Origin" not in other.headers


def test_missing_model_file_gives_503(tmp_path):
    c = backend_app.create_app(tmp_path / "nope.json").test_client()
    assert c.get("/api/health").status_code == 503
    assert c.post("/api/detect", json={"record": {}}).status_code == 503


def test_samples_endpoint(client, export):
    exp, _ = export
    r = client.get("/api/samples")
    assert r.status_code == 200 and r.json["count"] == len(exp["samples"])
    first = r.json["samples"][0]
    assert first["id"] == 0 and set(first["values"]) == {f["name"] for f in exp["features"]}
