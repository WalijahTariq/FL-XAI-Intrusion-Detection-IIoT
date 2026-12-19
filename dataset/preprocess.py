"""Write the preprocessed Edge-IIoTset table used by the models.

Steps (src/preprocessing.py): drop MITM and Fingerprinting, relabel Ransomware
as Zero_Day, drop identifier/payload columns, optionally fix the "0"/"0.0"
artifact, label-encode text features, fill missing numbers with the median,
and standardise every feature. SMOTE is applied later, during training.

    python dataset/preprocess.py                  # paper preprocessing
    python dataset/preprocess.py --fix-artifact   # leak-free version
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import data_loader, preprocessing  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fix-artifact", action="store_true", help='unify the "0"/"0.0" spellings first')
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "processed_dataset.csv.gz")
    args = ap.parse_args(argv)

    raw = data_loader.load_raw_dataset()
    pre = preprocessing.preprocess(raw, fix_artifact=args.fix_artifact)
    table = pd.DataFrame(pre.X, columns=pre.feature_names)
    table["Attack_type"] = [pre.class_names[i] for i in pre.y]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, compression="gzip")
    print(f"{len(table):,} rows x {len(pre.feature_names)} features, {len(pre.class_names)} classes -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
