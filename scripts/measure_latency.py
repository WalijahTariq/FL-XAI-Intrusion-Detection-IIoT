"""Measure response times of the deployed platform (for the paper's EC2 metrics).

    python scripts/measure_latency.py --api http://<EC2-IP>:8000 --web http://<EC2-IP> -n 50

Registers a throw-away user, then times n requests to each endpoint and prints
mean, median, p95 and max in milliseconds (also saved to outputs/latency.json).
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def request(method: str, url: str, body: dict | None = None, token: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def timed(fn, n: int) -> dict:
    fn()  # warm-up
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    return {"n": n, "mean_ms": round(statistics.mean(ms), 1), "median_ms": round(statistics.median(ms), 1),
            "p95_ms": round(ms[max(0, int(0.95 * n) - 1)], 1), "max_ms": round(ms[-1], 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--web", default="http://localhost:3000")
    ap.add_argument("-n", type=int, default=50)
    a = ap.parse_args()
    api, web = a.api.rstrip("/"), a.web.rstrip("/")

    token = request("POST", f"{api}/api/auth/register",
                    {"name": "Latency", "email": f"lat-{uuid.uuid4().hex[:8]}@example.com", "password": "secret123"})["token"]
    tests = {
        "website (GET /)": lambda: urllib.request.urlopen(web + "/", timeout=60).read(),
        "PHP health (GET /api/health, calls ML service)": lambda: request("GET", f"{api}/api/health"),
        "catalog (GET /api/catalog)": lambda: request("GET", f"{api}/api/catalog"),
        "detection (POST /api/detections: PHP -> ML -> SQLite)":
            lambda: request("POST", f"{api}/api/detections", {"sample_id": 0, "model": "main"}, token),
    }
    results = {}
    print(f"{'Endpoint':58s} {'mean':>8s} {'median':>8s} {'p95':>8s} {'max':>8s}  (ms, n={a.n})")
    for name, fn in tests.items():
        r = timed(fn, a.n)
        results[name] = r
        print(f"{name:58s} {r['mean_ms']:8.1f} {r['median_ms']:8.1f} {r['p95_ms']:8.1f} {r['max_ms']:8.1f}")
    out = ROOT / "outputs" / "latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"api": api, "web": web, "results": results}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
