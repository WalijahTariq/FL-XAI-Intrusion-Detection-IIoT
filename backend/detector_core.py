"""Attack detector used by the Flask API.

Reads detector.json (written by scripts/run_pipeline.py) and repeats the same
steps as the browser (frontend/src/detector.ts) and Python (src/detector.py):

  raw record -> preprocessing (text codes, medians, "0"/"0.0" fix, z-score)
             -> LightGBM trees -> softmax probabilities
             -> Normal / attack type / "Unknown attack" (below the threshold)

Plain Python only (no numpy, no LightGBM), so the backend image stays small.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

NORMAL = "Normal"
UNKNOWN = "Unknown attack"


def _is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return str(v).strip() == ""


class Detector:
    def __init__(self, export: dict):
        self.export = export
        self.features = export["features"]
        self.absent = set(export.get("absent_spellings", ["0.0", "0"]))
        self.models = export["models"]

    @classmethod
    def from_file(cls, path: str | Path) -> "Detector":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ steps
    def transform(self, record: dict) -> list[float]:
        x = []
        for f in self.features:
            v = record.get(f["name"])
            if f["kind"] == "text":
                s = "missing" if _is_missing(v) else str(v).strip()
                if s in self.absent:
                    s = "0"
                codes = f["codes"]
                value = codes.get(s, len(codes))  # unseen text -> new code
            else:
                try:
                    value = float(str(v).strip()) if not _is_missing(v) else math.nan
                except ValueError:
                    value = math.nan
                if not math.isfinite(value):
                    value = f.get("median", 0.0)
            x.append((value - f["mean"]) / f["scale"])
        return x

    @staticmethod
    def _tree_value(tree: dict, x: list[float]) -> float:
        feature, threshold = tree["feature"], tree["threshold"]
        left, right = tree["left"], tree["right"]
        i = 0
        while feature[i] >= 0:
            i = left[i] if x[feature[i]] <= threshold[i] else right[i]
        return tree["value"][i]

    def predict_proba(self, model_key: str, x: list[float]) -> list[float]:
        model = self.models[model_key]
        k = model["num_class"]
        raw = [0.0] * k
        for j, tree in enumerate(model["trees"]):
            raw[j % k] += self._tree_value(tree, x)
        m = max(raw)
        e = [math.exp(r - m) for r in raw]
        s = sum(e)
        return [v / s for v in e]

    def classify(self, record: dict, model_key: str = "main") -> dict:
        model = self.models[model_key]
        p = self.predict_proba(model_key, self.transform(record))
        ranking = sorted(({"cls": c, "p": v} for c, v in zip(model["classes"], p)),
                         key=lambda r: -r["p"])
        best = ranking[0]
        if best["p"] < model["threshold"]:
            kind, label = "unknown", UNKNOWN
        elif best["cls"] == NORMAL:
            kind, label = "normal", NORMAL
        else:
            kind, label = "attack", best["cls"]
        return {
            "kind": kind,
            "label": label,
            "predicted_class": best["cls"],
            "confidence": best["p"],
            "threshold": model["threshold"],
            "ranking": ranking,
        }

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "description": self.export.get("description"),
            "known_accept_rate": self.export.get("known_accept_rate"),
            "features": [{"name": f["name"], "kind": f["kind"]} for f in self.features],
            "models": {
                k: {
                    "title": m["title"],
                    "held_out": m["held_out"],
                    "classes": m["classes"],
                    "threshold": m["threshold"],
                    "n_trees": len(m["trees"]),
                    "evaluation": m["evaluation"],
                }
                for k, m in self.models.items()
            },
        }
