"""Real, local ML training and prediction utilities for each standalone project.

The delivered applications use synthetic demonstration data by default.  This module
never claims that a prediction is a certified real-world safety decision.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import time
import warnings
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DatasetError(ValueError):
    """A safe, user-readable dataset or configuration error."""


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add three deterministic domain interactions to the ten selected columns.

    Operations are resolved by numeric-column position at fit time, so renamed
    user CSV columns still work.  The transformer is pickleable with joblib.
    """

    def __init__(self, operations=None):
        self.operations = operations or []

    def fit(self, X, y=None):
        self.numeric_columns_ = list(X.select_dtypes(include=[np.number]).columns)
        self.resolved_operations_ = []
        for operation in self.operations:
            try:
                left = self.numeric_columns_[int(operation["left"])]
                right = self.numeric_columns_[int(operation["right"])]
            except (IndexError, KeyError, TypeError, ValueError):
                continue
            self.resolved_operations_.append({**operation, "left_column": left, "right_column": right})
        return self

    def transform(self, X):
        X = X.copy()
        for operation in getattr(self, "resolved_operations_", []):
            left = pd.to_numeric(X[operation["left_column"]], errors="coerce").astype(float)
            right = pd.to_numeric(X[operation["right_column"]], errors="coerce").astype(float)
            op = operation["op"]
            if op == "multiply":
                value = left * right
            elif op == "ratio":
                value = left / (right.abs() + 1e-6)
            elif op == "subtract":
                value = left - right
            else:
                continue
            X[operation["name"]] = value.replace([np.inf, -np.inf], np.nan)
        return X


def _json_value(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def column_metadata(df: pd.DataFrame) -> dict:
    """Return JSON-safe schema information used by the dynamic dropdown UI."""
    result = {}
    for column in df.columns:
        series = df[column]
        numeric = pd.api.types.is_numeric_dtype(series)
        non_null = series.dropna()
        item = {
            "name": str(column), "numeric": bool(numeric),
            "dtype": str(series.dtype), "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if numeric:
            values = pd.to_numeric(series, errors="coerce")
            item.update({"min": _json_value(values.min()), "max": _json_value(values.max()),
                         "mean": _json_value(values.mean()), "median": _json_value(values.median())})
        else:
            counts = non_null.astype(str).value_counts().head(40)
            item["values"] = [str(v) for v in counts.index.tolist()]
            item["top"] = str(counts.index[0]) if len(counts) else ""
        result[str(column)] = item
    return result


def _safe_member_name(name: str) -> Path:
    # Zip archives always use POSIX separators. Reject traversal and absolute paths.
    pure = PurePosixPath(name.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise DatasetError("Unsafe path inside the ZIP archive.")
    if any(":" in part for part in pure.parts):
        raise DatasetError("Unsafe drive path inside the ZIP archive.")
    return Path(*pure.parts)


def extract_dataset(upload_path: str | Path, destination: str | Path) -> tuple[Path, pd.DataFrame, Path]:
    """Extract only data/document/image files and select a usable CSV.

    No executable, symlink or arbitrary archive member is written. The selected
    CSV must have at least eleven columns (ten inputs plus a target).
    """
    upload_path = Path(upload_path)
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    allowed = {".csv", ".txt", ".md", ".json", ".png", ".jpg", ".jpeg"}
    if zipfile_is_zip(upload_path):
        import zipfile
        total = 0
        count = 0
        with zipfile.ZipFile(upload_path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                count += 1
                if count > 250:
                    raise DatasetError("The archive contains too many files (maximum 250).")
                total += info.file_size
                if total > 45 * 1024 * 1024:
                    raise DatasetError("Extracted dataset is too large (maximum 45 MB).")
                relative = _safe_member_name(info.filename)
                if relative.suffix.lower() not in allowed:
                    raise DatasetError(f"Unsupported file in dataset ZIP: {relative.name}. Use CSV, JSON, TXT, MD or images only.")
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(target, "wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    else:
        if upload_path.suffix.lower() != ".csv":
            raise DatasetError("Upload a .csv file or a .zip dataset archive.")
        shutil.copy2(upload_path, destination / "dataset.csv")

    candidates = []
    errors = []
    for csv_path in destination.rglob("*.csv"):
        try:
            frame = pd.read_csv(csv_path)
            if len(frame.columns) >= 11 and len(frame) >= 40:
                candidates.append((len(frame) * len(frame.columns), csv_path, frame))
        except Exception as exc:
            errors.append(f"{csv_path.name}: {exc}")
    if not candidates:
        detail = f" {errors[0]}" if errors else ""
        raise DatasetError("No usable dataset CSV found. Include at least 40 rows and 11 columns (10 features + target)." + detail)
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, selected, frame = candidates[0]
    if len(frame) > 6000:
        raise DatasetError("For responsive local training, use at most 6,000 rows per dataset.")
    if len(frame.columns) > 120:
        raise DatasetError("Use at most 120 columns per dataset.")
    return selected, frame, destination


def zipfile_is_zip(path: Path) -> bool:
    import zipfile
    return zipfile.is_zipfile(path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _coerce_features(frame: pd.DataFrame, features: list[str], metadata: dict) -> pd.DataFrame:
    result = frame.loc[:, features].copy()
    for name in features:
        if metadata.get(name, {}).get("numeric", False):
            result[name] = pd.to_numeric(result[name], errors="coerce")
        else:
            result[name] = result[name].astype("object").where(result[name].notna(), np.nan)
    return result


def validate_training_frame(df: pd.DataFrame, features: list[str], target: str, config: dict) -> pd.DataFrame:
    if len(features) != 10 or len(set(features)) != 10:
        raise DatasetError("Select exactly ten different input features.")
    missing = [name for name in features + [target] if name not in df.columns]
    if missing:
        raise DatasetError("Columns not found: " + ", ".join(missing))
    if target in features:
        raise DatasetError("The target cannot also be an input feature.")
    clean = df.dropna(subset=[target]).copy()
    if len(clean) < 80:
        raise DatasetError("At least 80 rows with a non-missing target are required.")
    task = config["model"]["task"]
    if task == "regression":
        clean[target] = pd.to_numeric(clean[target], errors="coerce")
        clean = clean.dropna(subset=[target])
        if clean[target].nunique() < 10:
            raise DatasetError("Regression target must be numeric with at least ten distinct values.")
    else:
        # Numeric class labels are retained as integers where possible; text labels work too.
        if pd.api.types.is_numeric_dtype(clean[target]):
            clean[target] = pd.to_numeric(clean[target], errors="coerce")
            clean = clean.dropna(subset=[target])
            if clean[target].nunique() > 20:
                raise DatasetError("Classification target has too many distinct values. Choose a class label or use a regression project.")
            if np.allclose(clean[target] % 1, 0):
                clean[target] = clean[target].astype(int)
        else:
            clean[target] = clean[target].astype(str)
        counts = clean[target].value_counts()
        if len(counts) < 2:
            raise DatasetError("Classification target needs at least two classes.")
        if counts.min() < 8:
            raise DatasetError("Each target class needs at least 8 rows for local validation.")
        expected = len(config["target"].get("classes", []))
        if expected and len(counts) != expected:
            raise DatasetError(f"This project expects {expected} target classes; uploaded target has {len(counts)}.")
    return clean


def build_pipeline(config: dict) -> Pipeline:
    family = config["model"]["family"]
    task = config["model"]["task"]
    if family == "hist_gradient_boosting":
        if task == "classification":
            estimator = HistGradientBoostingClassifier(max_iter=125, learning_rate=0.08, max_leaf_nodes=15,
                                                        min_samples_leaf=15, l2_regularization=1.0, random_state=42)
        else:
            estimator = HistGradientBoostingRegressor(max_iter=125, learning_rate=0.08, max_leaf_nodes=15,
                                                       min_samples_leaf=15, l2_regularization=1.0, random_state=42)
    elif family == "random_forest":
        if task == "classification":
            estimator = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=3,
                                                class_weight="balanced", n_jobs=-1, random_state=42)
        else:
            estimator = RandomForestRegressor(n_estimators=150, max_depth=16, min_samples_leaf=3,
                                               n_jobs=-1, random_state=42)
    elif family == "deep_mlp":
        if task == "classification":
            estimator = MLPClassifier(hidden_layer_sizes=(96, 48, 24), activation="relu", solver="adam",
                                      alpha=0.0005, batch_size=32, learning_rate_init=0.0007, max_iter=220,
                                      early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                      random_state=42)
        else:
            estimator = MLPRegressor(hidden_layer_sizes=(96, 48, 24), activation="relu", solver="adam",
                                     alpha=0.001, batch_size=64, learning_rate_init=0.001, max_iter=110,
                                     early_stopping=True, validation_fraction=0.15, n_iter_no_change=12,
                                     random_state=42)
    else:
        raise DatasetError("Unknown model family in project configuration.")

    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ], remainder="drop", sparse_threshold=0.0)
    return Pipeline([("domain_features", DomainFeatureEngineer(config.get("engineering", []))),
                     ("preprocessor", preprocessor), ("model", estimator)])


def prepare_input_row(input_values: dict, features: list[str], metadata: dict) -> pd.DataFrame:
    row = {}
    for name in features:
        value = input_values.get(name, "")
        info = metadata.get(name, {})
        if info.get("numeric", False):
            if value in (None, ""):
                value = info.get("median", 0)
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise DatasetError(f"Enter a numeric value for {name}.") from exc
            if not math.isfinite(number):
                raise DatasetError(f"Enter a finite numeric value for {name}.")
            row[name] = number
        else:
            if value in (None, ""):
                value = info.get("top", "")
            row[name] = str(value)
    return pd.DataFrame([row], columns=features)


def _classification_metrics(y_true, y_pred, pipeline, X_test) -> dict:
    labels = sorted(pd.unique(y_true).tolist(), key=lambda value: str(value))
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist(),
        "class_labels": [str(v) for v in labels],
    }
    try:
        probabilities = pipeline.predict_proba(X_test)
        if len(labels) == 2:
            result["roc_auc"] = float(roc_auc_score(y_true, probabilities[:, 1]))
    except Exception:
        result["roc_auc"] = None
    return result


def execute_training(dataset_path: str | Path, features: list[str], target: str,
                     input_values: dict, config: dict, work_dir: str | Path,
                     progress: Optional[Callable[[int, str], None]] = None) -> dict:
    """Run all ten real processing stages and return a serializable result."""
    started = time.monotonic()
    dataset_path = Path(dataset_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    def mark(index: int, detail: str):
        if progress:
            progress(index, detail)

    mark(0, "Verifying dataset checksum and secure local storage")
    if not dataset_path.is_file():
        raise DatasetError("The registered dataset file is missing.")
    dataset_hash = sha256_file(dataset_path)
    mark(1, "Reading CSV schema and profiling columns")
    df = pd.read_csv(dataset_path)
    metadata = column_metadata(df)
    mark(2, "Validating ten feature dropdowns and target selection")
    clean = validate_training_frame(df, features, target, config)
    X = _coerce_features(clean, features, metadata)
    y = clean[target].copy()
    mark(3, "Profiling missing values and preparing imputation")
    missing_report = {name: int(X[name].isna().sum()) for name in features}
    mark(4, "Fitting domain-specific interaction features")
    engineer = DomainFeatureEngineer(config.get("engineering", []))
    engineered_preview = engineer.fit_transform(X)
    engineered_count = len(engineered_preview.columns)
    row = prepare_input_row(input_values, features, metadata)
    mark(5, "Creating a reproducible train/validation holdout")
    task = config["model"]["task"]
    stratify = None
    if task == "classification":
        counts = y.value_counts()
        if len(counts) > 1 and counts.min() >= 5:
            stratify = y
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(indices, test_size=0.22, random_state=42, stratify=stratify)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    mark(6, f"Running 3-fold cross-validation and fitting {config['model']['label']}")
    pipeline = build_pipeline(config)
    scoring = "f1_weighted" if task == "classification" else "r2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=3, scoring=scoring, n_jobs=1)
        pipeline.fit(X_train, y_train)
    mark(7, "Scoring holdout predictions and calculating evaluation metrics")
    predicted = pipeline.predict(X_test)
    if task == "classification":
        metrics = _classification_metrics(y_test, predicted, pipeline, X_test)
    else:
        residual = np.asarray(y_test, dtype=float) - np.asarray(predicted, dtype=float)
        metrics = {
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
            "r2": float(r2_score(y_test, predicted)),
            "residual_std": float(np.std(residual)),
        }
    metrics.update({"cv_mean": float(np.mean(cv_scores)), "cv_std": float(np.std(cv_scores)),
                    "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
                    "dataset_rows": int(len(clean)), "engineered_columns": int(engineered_count),
                    "missing_report": missing_report})
    mark(8, "Serializing the trained pipeline and model card")
    model_path = work_dir / "model.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    raw_prediction = pipeline.predict(row)[0]
    prediction = {"raw": _json_value(raw_prediction)}
    if task == "classification":
        classes = list(pipeline.classes_)
        class_index = classes.index(raw_prediction) if raw_prediction in classes else 0
        labels = config["target"].get("classes", [])
        label = labels[class_index] if class_index < len(labels) else str(raw_prediction)
        prediction["label"] = str(label)
        prediction["class"] = str(raw_prediction)
        try:
            probabilities = pipeline.predict_proba(row)[0]
            prediction["probabilities"] = [{"class": str(c), "label": labels[i] if i < len(labels) else str(c),
                                             "probability": float(probabilities[i])} for i, c in enumerate(classes)]
            prediction["confidence"] = float(max(probabilities))
        except Exception:
            prediction["probabilities"] = []
            prediction["confidence"] = None
    else:
        value = float(raw_prediction)
        unit = config["target"].get("unit", "")
        prediction["value"] = value
        prediction["label"] = f"{value:,.2f} {unit}".strip()
        spread = float(metrics.get("residual_std", 0.0)) * 1.96
        prediction["interval_low"] = float(value - spread)
        prediction["interval_high"] = float(value + spread)
        prediction["confidence"] = None
    model_card = {
        "project": config["title"], "project_slug": config["slug"], "algorithm": config["model"]["label"],
        "task": task, "deep_feedforward_network": bool(config["model"].get("deep")),
        "features": features, "target": target, "engineering": config.get("engineering", []),
        "dataset_sha256": dataset_hash, "dataset_rows": int(len(df)), "training_rows": int(len(clean)),
        "metrics": metrics, "prediction": prediction, "input_values": input_values,
        "synthetic_data": True, "created_at": pd.Timestamp.utcnow().isoformat(),
        "libraries": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                      "scikit_learn": sklearn.__version__},
        "limitations": config["disclaimer"],
    }
    metadata_path = work_dir / "model_card.json"
    metadata_path.write_text(json.dumps(model_card, indent=2, default=_json_value), encoding="utf-8")
    mark(9, "Prediction ready; committing the local SQL result")
    return {"metrics": metrics, "prediction": prediction, "model_path": str(model_path),
            "model_card_path": str(metadata_path), "model_card": model_card,
            "dataset_sha256": dataset_hash, "dataset_rows": int(len(df)),
            "training_rows": int(len(clean)), "features": features, "target": target,
            "input_values": input_values, "missing_report": missing_report,
            "training_seconds": round(time.monotonic() - started, 3),
            "engineered_columns": int(engineered_count)}


def extract_image_features(image_path: str | Path, config: dict) -> dict:
    """Extract three transparent image features for the multimodal demo.

    This is deliberately feature-level fusion, not a claim of an end-to-end CNN.
    """
    from PIL import Image
    names = [f["name"] for f in config["features"][:3]]
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((96, 96))
        array = np.asarray(image).astype(float) / 255.0
    brightness = float(array.mean())
    vegetation = float(np.clip((array[..., 1] - (array[..., 0] + array[..., 2]) / 2).mean() + 0.35, 0, 1))
    thermal = float(np.clip(array[..., 0].mean() * 0.75 + array.mean() * 0.25, 0, 1))
    return {names[0]: brightness, names[1]: vegetation, names[2]: thermal}
