"""Data cleaning, class abstraction, feature encoding and standardisation.

Implements the preprocessing stages described in the paper (Section III.B/D):
  * drop extremely underrepresented attack classes (MITM, Fingerprinting),
  * recode specialised attacks (Ransomware) into a generalized "Zero Day" label,
  * drop identifier / free-text columns,
  * label-encode low-cardinality categorical features,
  * standard-normalize numeric features (z-score).

Optional (novelty, ``config.FIX_ABSENCE_ARTIFACT``): unify the "0" / "0.0"
spellings of an absent field, which otherwise reveal the label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config

# Categorical columns above this cardinality are treated as free text and dropped.
CATEGORICAL_MAX_CARDINALITY = 30

# Columns that encode categorical (non-ordinal) protocol metadata and are
# label-encoded rather than standard-scaled.
CATEGORICAL_COLUMNS = [
    "http.request.method",
    "http.request.version",
    "mqtt.protoname",
]


class PreprocessingResult:
    """Container holding the transformed arrays and the fitted transformers."""

    def __init__(self, X, y, feature_names, class_names, label_encoder, scaler, report,
                 categorical_codes=None, numeric_medians=None, numeric_features=None):
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.class_names = class_names
        self.label_encoder = label_encoder
        self.scaler = scaler
        self.report = report
        # What a new raw row needs to be transformed the same way (used by the
        # browser detector): text -> code per categorical column, median per
        # numeric column (for missing values).
        self.categorical_codes = categorical_codes or {}
        self.numeric_medians = numeric_medians or {}
        self.numeric_features = numeric_features or []


def _clean_target(df: pd.DataFrame) -> pd.DataFrame:
    """Drop underrepresented classes and recode zero-day classes."""
    df = df[~df[config.ATTACK_TYPE_COLUMN].isin(config.DROPPED_CLASSES)].copy()
    df[config.ATTACK_TYPE_COLUMN] = df[config.ATTACK_TYPE_COLUMN].replace(
        config.ZERO_DAY_SOURCE_CLASSES, config.ZERO_DAY_LABEL
    )
    return df


def fix_absence_artifact(df: pd.DataFrame) -> pd.DataFrame:
    """Write an absent field the same way in every row.

    In the raw CSV, normal traffic writes an absent protocol field as "0" and
    attack traffic as "0.0". Label-encoded text columns (e.g. mqtt.protoname)
    then separate Normal from attacks perfectly. Mapping both spellings to "0"
    removes that shortcut (cf. arXiv:2608.15761). Numeric columns are not
    touched: there 0 and 0.0 are already the same number.
    """
    df = df.copy()
    replacement = {s: "0" for s in config.ABSENT_SPELLINGS}
    replacement.update({0.0: "0", 0: "0"})
    for col in df.columns:
        # pandas 3 stores text in a dedicated string dtype, so test "not numeric"
        if col != config.ATTACK_TYPE_COLUMN and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("object").replace(replacement)
    return df


def _is_numeric_series(series: pd.Series) -> bool:
    """Return True if a series is numeric after coercing empty values."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    coerced = pd.to_numeric(series, errors="coerce")
    # Treat as numeric if at least ~98% of non-null values coerce successfully.
    non_null = series.notna().sum()
    if non_null == 0:
        return False
    return (coerced.notna().sum() / non_null) >= 0.98


def preprocess(df: pd.DataFrame, top_k: int | None = None,
               fix_artifact: bool | None = None) -> PreprocessingResult:
    """Run the full preprocessing pipeline and return transformed data.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset from :func:`data_loader.load_raw_dataset`.
    top_k : int, optional
        If given, keep only the top-k most important features (RF selection is
        performed separately; this argument is reserved for downstream use).
    fix_artifact : bool, optional
        Unify the "0" / "0.0" absent-field spellings first. Defaults to
        ``config.FIX_ABSENCE_ARTIFACT``.

    Returns
    -------
    PreprocessingResult
    """
    report: dict[str, object] = {}
    if fix_artifact is None:
        fix_artifact = config.FIX_ABSENCE_ARTIFACT
    if fix_artifact:
        df = fix_absence_artifact(df)
    report["fix_absence_artifact"] = bool(fix_artifact)

    # 1. Class abstraction -------------------------------------------------
    df = _clean_target(df)
    report["classes_after_cleaning"] = df[config.ATTACK_TYPE_COLUMN].value_counts().to_dict()
    report["n_rows_after_cleaning"] = len(df)

    # 2. Drop binary label + identifier / free-text columns -----------------
    columns_to_drop = [
        c for c in [config.LABEL_COLUMN, *config.DROP_COLUMNS] if c in df.columns
    ]
    df = df.drop(columns=columns_to_drop)
    report["dropped_columns"] = columns_to_drop

    # 3. Separate features and target --------------------------------------
    y_series = df[config.ATTACK_TYPE_COLUMN]
    X = df.drop(columns=[config.ATTACK_TYPE_COLUMN])

    # 4. Classify feature columns ------------------------------------------
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    dropped_cols: list[str] = []

    for col in X.columns:
        series = X[col]
        if col in CATEGORICAL_COLUMNS:
            categorical_cols.append(col)
            continue
        if _is_numeric_series(series):
            numeric_cols.append(col)
        elif series.nunique(dropna=True) <= CATEGORICAL_MAX_CARDINALITY:
            categorical_cols.append(col)
        else:
            dropped_cols.append(col)

    report["numeric_features"] = numeric_cols
    report["categorical_features"] = categorical_cols
    report["auto_dropped_high_cardinality"] = dropped_cols

    # 5. Encode categorical features ---------------------------------------
    X_encoded = X.copy()
    categorical_codes: dict[str, dict[str, int]] = {}
    for col in categorical_cols:
        enc = LabelEncoder()
        X_encoded[col] = enc.fit_transform(X_encoded[col].fillna("missing").astype(str))
        categorical_codes[col] = {str(v): i for i, v in enumerate(enc.classes_)}

    # 6. Coerce numeric columns and impute missing values ------------------
    for col in numeric_cols:
        X_encoded[col] = pd.to_numeric(X_encoded[col], errors="coerce")

    medians = X_encoded[numeric_cols].median()
    if X_encoded[numeric_cols].isna().any().any():
        report["numeric_imputation"] = "median"
        X_encoded[numeric_cols] = X_encoded[numeric_cols].fillna(medians)
    numeric_medians = {c: float(v) if pd.notna(v) else 0.0 for c, v in medians.items()}

    # 7. Standard normalization --------------------------------------------
    scaler = StandardScaler()
    feature_names = list(X_encoded.columns)
    X_scaled = scaler.fit_transform(X_encoded)

    # 8. Encode target -----------------------------------------------------
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_series)
    class_names = list(label_encoder.classes_)

    report["feature_names"] = feature_names
    report["n_features"] = len(feature_names)

    return PreprocessingResult(
        X=X_scaled,
        y=y,
        feature_names=feature_names,
        class_names=class_names,
        label_encoder=label_encoder,
        scaler=scaler,
        report=report,
        categorical_codes=categorical_codes,
        numeric_medians=numeric_medians,
        numeric_features=numeric_cols,
    )


def label_distribution_before_after(raw_counts: dict, cleaned_counts: dict) -> pd.DataFrame:
    """Build a small comparison table of class counts before/after cleaning."""
    before = pd.Series(raw_counts, name="before")
    after = pd.Series(cleaned_counts, name="after")
    return pd.concat([before, after], axis=1).fillna(0).astype(int)
