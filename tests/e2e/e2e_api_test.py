"""End-to-end tests of the running stack (docker compose up -d --build).

Every request goes to the PHP API, which talks to the Python ML service over
the Docker network, so this checks the full chain:
    browser/Next.js -> PHP backend -> Python ML service -> PHP -> SQLite

Flows covered: health, registration/login/logout, catalog list + details,
example records, detection submission (example and typed record), the
zero-day demo model, results history and details, per-user privacy, CORS,
research metrics, and the frontend pages. It also checks that the class
probabilities returned through PHP equal those computed by Python/LightGBM at
training time (artifacts/detector.json -> verification).

Standard library only. Exit code 1 on the first failed assertion, which blocks
deployment in .github/workflows/integration-e2e.yml.

    python tests/e2e/e2e_api_test.py [--api http://localhost:8000] [--web http://localhost:3000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PASSED: list[str] = []


def call(method: str, url: str, body: dict | None = None, token: str | None = None,
         headers: dict | None = None) -> tuple[int, dict, dict]:
    data = None if body is None else json.dumps(body).encode()
    h = {"Accept": "application/json", **(headers or {})}
    if body is not None:
        h["Content-Type"] = "application/json"
    if token:
        h["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw, status, rh = r.read(), r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        raw, status, rh = e.read(), e.code, dict(e.headers)
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {"_text": raw.decode(errors="replace")}
    return status, payload if isinstance(payload, dict) else {"_list": payload}, {k.lower(): v for k, v in rh.items()}


def check(name: str, condition: bool, detail: object = "") -> None:
    if not condition:
        print(f"[FAIL] {name} {detail}")
        sys.exit(1)
    PASSED.append(name)
    print(f"[ok]   {name}")


def wait_for(url: str, seconds: int) -> None:
    end = time.time() + seconds
    while time.time() < end:
        try:
            if call("GET", url)[0] == 200:
                return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    print(f"[FAIL] {url} not ready after {seconds}s")
    sys.exit(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--web", default="http://localhost:3000")
    ap.add_argument("--detector", type=Path, default=ROOT / "artifacts" / "detector.json")
    ap.add_argument("--wait", type=int, default=120)
    a = ap.parse_args(argv)
    api, web = a.api.rstrip("/"), a.web.rstrip("/")
    exp = json.loads(a.detector.read_text(encoding="utf-8"))

    # ---- health -------------------------------------------------------------
    wait_for(f"{api}/api/health", a.wait)
    s, h, _ = call("GET", f"{api}/api/health")
    check("PHP API healthy, database + ML service reachable",
          s == 200 and h["database"] == "ok" and h["ml_service"] == "ok", h)

    # ---- frontend -------------------------------------------------------------
    wait_for(f"{web}/", a.wait)
    for page in ("/", "/login/", "/register/", "/catalog/", "/detect/", "/history/"):
        req = urllib.request.Request(web + page)
        with urllib.request.urlopen(req, timeout=30) as r:
            html = r.read().decode()
        check(f"frontend page {page} served", r.status == 200 and "FL-XAI" in html)

    # ---- auth -----------------------------------------------------------------
    email = f"e2e-{uuid.uuid4().hex[:8]}@example.com"
    s, reg, _ = call("POST", f"{api}/api/auth/register", {"name": "E2E User", "email": email, "password": "secret123"})
    check("register a new user", s == 201 and len(reg.get("token", "")) == 64, reg)
    s, _, _ = call("POST", f"{api}/api/auth/register", {"name": "Again", "email": email, "password": "secret123"})
    check("duplicate email rejected (409)", s == 409)
    s, _, _ = call("POST", f"{api}/api/auth/login", {"email": email, "password": "wrong-password"})
    check("wrong password rejected (401)", s == 401)
    s, login, _ = call("POST", f"{api}/api/auth/login", {"email": email, "password": "secret123"})
    token = login.get("token", "")
    check("login returns a token", s == 200 and token != "", login)
    s, me, _ = call("GET", f"{api}/api/auth/me", token=token)
    check("me returns the user", s == 200 and me["user"]["email"] == email, me)
    s, _, _ = call("POST", f"{api}/api/detections", {"sample_id": 0})
    check("detection without login rejected (401)", s == 401)

    # ---- catalog --------------------------------------------------------------
    s, cat, _ = call("GET", f"{api}/api/catalog")
    ids = [c["id"] for c in cat.get("classes", [])]
    check("catalog lists 13 traffic classes", s == 200 and len(ids) == 13 and "Normal" in ids, ids)
    s, det, _ = call("GET", f"{api}/api/catalog/DDoS_UDP")
    check("catalog details for DDoS_UDP", s == 200 and det["category"] == "DDoS" and len(det["examples"]) > 0, det)
    s, _, _ = call("GET", f"{api}/api/catalog/NotAClass")
    check("unknown class gives 404", s == 404)
    s, samples, _ = call("GET", f"{api}/api/samples")
    check("example records listed", s == 200 and len(samples["samples"]) == len(exp["samples"]))
    s, one, _ = call("GET", f"{api}/api/samples/0")
    check("example record has all features", s == 200 and set(one["values"]) == {f["name"] for f in exp["features"]})

    # ---- research inference through PHP -> ML ------------------------------------
    main = exp["models"]["main"]
    expected = exp["verification"]["probabilities"]["main"]
    worst, correct = 0.0, 0
    for i, sample in enumerate(exp["samples"]):
        s, res, _ = call("POST", f"{api}/api/detections", {"sample_id": i, "model": "main"}, token)
        if s != 201:
            check(f"detection for example {i}", False, res)
        r = res["result"]
        s, full, _ = call("GET", f"{api}/api/detections/{r['id']}", token=token)
        got = {x["cls"]: x["p"] for x in full["result"]["ranking"]}
        for c, cls in enumerate(main["classes"]):
            worst = max(worst, abs(got[cls] - expected[i][c]))
        correct += bool(r["correct"])
    n = len(exp["samples"])
    check(f"{n} example records classified and saved", True)
    check(f"probabilities via PHP equal Python/LightGBM (max diff {worst:.1e})", worst < 1e-6)
    check(f"examples answered correctly: {correct}/{n} (at least 80%)", correct >= 0.8 * n)

    held = exp["models"].get("zero_day_demo", {}).get("held_out")
    if held:
        idx = next(i for i, x in enumerate(exp["samples"]) if x["label"] == held)
        s, res, _ = call("POST", f"{api}/api/detections", {"sample_id": idx, "model": "zero_day_demo"}, token)
        check(f"zero-day demo: never-seen {held} is not called Normal",
              s == 201 and res["result"]["kind"] in ("unknown", "attack"), res)

    normal = next(x for x in exp["samples"] if x["label"] == "Normal")
    typed = {k: str(v) for k, v in normal["values"].items()}
    s, res, _ = call("POST", f"{api}/api/detections", {"record": typed, "model": "main"}, token)
    check("typed record accepted and classified", s == 201 and res["result"]["correct"] is None, res)
    s, _, _ = call("POST", f"{api}/api/detections", {"record": {"a": ["x"]}}, token)
    check("invalid record rejected (422)", s == 422)

    # ---- results history --------------------------------------------------------
    s, hist, _ = call("GET", f"{api}/api/detections", token=token)
    expected_count = n + (1 if held else 0) + 1
    check(f"history lists all {expected_count} results", s == 200 and len(hist["results"]) == expected_count, len(hist.get("results", [])))
    first_id = hist["results"][-1]["id"]
    s2, other, _ = call("POST", f"{api}/api/auth/register",
                        {"name": "Other", "email": f"o-{uuid.uuid4().hex[:8]}@example.com", "password": "secret123"})
    s, _, _ = call("GET", f"{api}/api/detections/{first_id}", token=other["token"])
    check("another user cannot see my results (404)", s2 == 201 and s == 404)

    # ---- CORS -------------------------------------------------------------------
    s, _, h = call("OPTIONS", f"{api}/api/detections", headers={"Origin": web})
    check("CORS preflight allows the frontend", s == 204 and h.get("access-control-allow-origin") == web, h)
    s, _, h = call("GET", f"{api}/api/catalog", headers={"Origin": "http://evil.example"})
    check("CORS blocks other origins", "access-control-allow-origin" not in h)

    # ---- research metrics ---------------------------------------------------------
    s, m, _ = call("GET", f"{api}/api/metrics")
    check("research metrics available", s == 200 and m.get("final_model") and m.get("zero_day"), list(m))

    s, _, _ = call("POST", f"{api}/api/auth/logout", token=token)
    s2, _, _ = call("GET", f"{api}/api/auth/me", token=token)
    check("logout ends the session", s == 200 and s2 == 401)

    print(f"\nAll {len(PASSED)} end-to-end checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
