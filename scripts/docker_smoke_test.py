"""Check the running Docker Compose stack (website + Flask API) works.

Run after `docker compose up -d` (CI does this on every push):
    python scripts/docker_smoke_test.py

Checks
  1. the API is healthy and both models are loaded,
  2. every example record in detector.json sent to POST /api/detect gets the
     same class probabilities as Python/LightGBM computed when the model was
     trained (detector.json -> verification),
  3. the API allows requests from the website's address (CORS),
  4. the website and its results.json / detector.json are served.

Standard library only, so it runs on any machine with Python 3.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get(url: str, headers: dict | None = None, timeout: float = 10):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, dict(r.headers), r.read()


def post_json(url: str, body: dict, headers: dict | None = None):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, dict(r.headers), json.loads(r.read())


def wait_for(url: str, seconds: int) -> None:
    deadline = time.time() + seconds
    last = None
    while time.time() < deadline:
        try:
            if get(url, timeout=5)[0] == 200:
                return
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last = exc
        time.sleep(2)
    raise SystemExit(f"FAILED: {url} not ready after {seconds}s ({last})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:5000")
    ap.add_argument("--web", default="http://localhost:8080")
    ap.add_argument("--detector", type=Path, default=ROOT / "frontend" / "public" / "detector.json")
    ap.add_argument("--wait", type=int, default=90, help="seconds to wait for the services")
    args = ap.parse_args(argv)

    exp = json.loads(args.detector.read_text(encoding="utf-8"))

    wait_for(f"{args.api}/api/health", args.wait)
    _, _, body = get(f"{args.api}/api/health")
    health = json.loads(body)
    assert health["status"] == "ok", health
    assert set(health["models"]) == set(exp["models"]), health
    print(f"[ok] API healthy, models: {', '.join(health['models'])}")

    worst = 0.0
    for key, model in exp["models"].items():
        records = [s["values"] for s in exp["samples"]]
        status, _, res = post_json(f"{args.api}/api/detect", {"records": records, "model": key})
        assert status == 200 and res["count"] == len(records), res
        expected = exp["verification"]["probabilities"][key]
        for i, r in enumerate(res["results"]):
            got = {x["cls"]: x["p"] for x in r["ranking"]}
            for c, cls in enumerate(model["classes"]):
                worst = max(worst, abs(got[cls] - expected[i][c]))
        labels = {}
        for r in res["results"]:
            labels[r["label"]] = labels.get(r["label"], 0) + 1
        print(f"[ok] POST /api/detect model={key}: {len(records)} records in {res['elapsed_ms']} ms -> {labels}")
    if worst > 1e-6:
        raise SystemExit(f"FAILED: API probabilities differ from Python by {worst:.2e}")
    print(f"[ok] API answers match Python/LightGBM (max difference {worst:.1e})")

    origin = args.web
    _, headers, _ = post_json(f"{args.api}/api/detect", {"record": exp["samples"][0]["values"]},
                              headers={"Origin": origin})
    allowed = {k.lower(): v for k, v in headers.items()}.get("access-control-allow-origin")
    if allowed not in (origin, "*"):
        raise SystemExit(f"FAILED: API does not allow requests from {origin} (CORS header: {allowed})")
    print(f"[ok] CORS allows the website ({origin})")

    try:
        post_json(f"{args.api}/api/detect", {"nothing": 1})
        raise SystemExit("FAILED: a bad request was accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code == 400, exc.code
    print("[ok] bad request rejected with 400")

    wait_for(f"{args.web}/", args.wait)
    _, _, page = get(f"{args.web}/")
    assert b'id="app"' in page, "website HTML looks wrong"
    for f in ("results.json", "detector.json"):
        status, _, data = get(f"{args.web}/{f}")
        json.loads(data)
        print(f"[ok] website serves {f} ({len(data) / 1e6:.1f} MB)")
    print("All Docker smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
