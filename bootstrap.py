"""Train the included synthetic dataset and regenerate the bundled model/report.
Run after installing requirements: python bootstrap.py
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from project_config import CONFIG
from ml_pipeline import execute_training, extract_dataset
from pdf_reports import build_document_pdf

ROOT = Path(__file__).resolve().parent


def main():
    artifacts = ROOT / "artifacts"
    if artifacts.exists():
        shutil.rmtree(artifacts)
    artifacts.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="ai_project_bootstrap_") as temporary:
        selected, frame, _ = extract_dataset(ROOT / "data" / CONFIG["dataset_zip"], Path(temporary) / "dataset")
        features = [f["name"] for f in CONFIG["features"]]
        values = {f["name"]: f["default"] for f in CONFIG["features"]}
        result = execute_training(selected, features, CONFIG["target"]["name"], values, CONFIG, artifacts)
    (artifacts / "model.joblib").replace(artifacts / "bundled_model.joblib")
    (artifacts / "model_card.json").replace(artifacts / "bundled_model_card.json")
    (artifacts / "bundled_metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    (artifacts / "bundled_prediction.json").write_text(json.dumps(result["prediction"], indent=2), encoding="utf-8")
    build_document_pdf(ROOT / "docs" / "Project_Report.pdf", CONFIG, "Project_Report", result["metrics"])
    print(json.dumps({"project": CONFIG["slug"], "status": "trained", "metrics": result["metrics"],
                      "prediction": result["prediction"], "model_bytes": (artifacts / "bundled_model.joblib").stat().st_size}, default=str))


if __name__ == "__main__":
    main()
