"""End-to-end acceptance test: python tests/smoke_test.py
Uses the real bundled ZIP upload, real background training, SQLite and PDF routes.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INSTANCE = ROOT / "instance"
if INSTANCE.exists():
    shutil.rmtree(INSTANCE)

from app import app, CONFIG  # noqa: E402


def main() -> None:
    checks = []
    def check(name, condition, detail=""):
        if not condition:
            raise AssertionError(f"{name}: {detail}")
        checks.append(name)
        print(f"PASS {name}")

    app.config.update(TESTING=True)
    client = app.test_client()

    def token(path="/studio"):
        response = client.get(path)
        check(f"GET {path} succeeds", response.status_code == 200, str(response.status_code))
        match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
        if not match:
            raise AssertionError(f"CSRF token not found at {path}")
        return match.group(1).decode()

    response = client.get("/")
    check("Cinematic home renders", response.status_code == 200 and CONFIG["title"].encode() in response.data)
    check("Local hero image renders", client.get("/static/images/hero.jpg").status_code == 200)
    check("Health endpoint is local and honest", client.get("/health").get_json()["synthetic_demo"] is True)
    bundled = ROOT / "data" / CONFIG["dataset_zip"]
    check("Specific dataset ZIP exists", bundled.is_file() and bundled.stat().st_size > 1000)
    check("Bundled dataset download works", client.get("/dataset/bundled/download").status_code == 200)

    csrf = token()
    with bundled.open("rb") as handle:
        response = client.post("/upload", data={"csrf_token": csrf, "dataset_file": (io.BytesIO(handle.read()), CONFIG["dataset_zip"])}, content_type="multipart/form-data")
    check("Real dataset ZIP upload accepted", response.status_code in (302, 303), response.data[:500].decode(errors="replace"))
    location = response.headers.get("Location", "")
    dataset_id = location.rstrip("/").split("/")[-1]
    check("Upload redirects to configuration", "/configure/" in location, location)
    configure = client.get(location)
    check("Configuration page renders", configure.status_code == 200)
    feature_selects = re.findall(rb'name="feature_\d+"', configure.data)
    check("Exactly ten feature dropdowns", len(feature_selects) == 10, str(len(feature_selects)))
    check("Target dropdown exists", b'name="target"' in configure.data)
    for feature in CONFIG["features"]:
        check(f"Default column available: {feature['name']}", feature["name"].encode() in configure.data)

    csrf = token(location)
    form = {"csrf_token": csrf, "dataset_id": dataset_id, "target": CONFIG["target"]["name"],
            "user_name": "Automated acceptance", "site_label": "Local smoke-test scenario"}
    for index, feature in enumerate(CONFIG["features"], 1):
        form[f"feature_{index}"] = feature["name"]
        form[f"value_{index}"] = str(feature["default"])
    response = client.post("/train", data=form, content_type="multipart/form-data")
    check("Training job accepted", response.status_code in (302, 303), response.data[:500].decode(errors="replace"))
    job_location = response.headers.get("Location", "")
    job_id = job_location.rstrip("/").split("/")[-1]
    check("Processing page renders", client.get(job_location).status_code == 200)

    deadline = time.monotonic() + 360
    state = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        check("Job status API responds", response.status_code == 200)
        state = response.get_json()
        if state["status"] in {"complete", "error"}:
            break
        time.sleep(0.25)
    check("Training completed before timeout", state.get("status") == "complete", json.dumps(state)[:1500])
    check("Ten processing stages reported", len(state.get("stages", [])) == 10)
    check("Every processing stage completed", all(stage["status"] == "complete" for stage in state["stages"]))
    check("Metrics were calculated", bool(state.get("metrics")))
    check("Prediction was calculated", bool(state.get("prediction", {}).get("label")))

    result = client.get(f"/results/{job_id}")
    check("Result report renders", result.status_code == 200 and b"Your intelligence report" in result.data)
    pdf = client.get(f"/results/{job_id}/pdf")
    check("Real PDF downloads", pdf.status_code == 200 and pdf.data.startswith(b"%PDF") and len(pdf.data) > 5000, str(len(pdf.data)))
    model = client.get(f"/results/{job_id}/model")
    check("Trained joblib model downloads", model.status_code == 200 and len(model.data) > 1000)
    history = client.get("/history")
    check("SQLite history renders", history.status_code == 200 and b"Automated acceptance" in history.data)
    with sqlite3.connect(INSTANCE / "results.db") as db:
        count = db.execute("SELECT COUNT(*) FROM predictions WHERE job_id=?", (job_id,)).fetchone()[0]
        job_status = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
    check("Prediction committed to SQLite exactly once", count == 1, str(count))
    check("Job committed as complete", job_status == "complete")

    # Negative path: malformed upload must be rejected without creating a dataset.
    csrf = token()
    bad = client.post("/upload", data={"csrf_token": csrf, "dataset_file": (io.BytesIO(b"a,b\n1,2\n"), "bad.csv")}, content_type="multipart/form-data")
    check("Malformed dataset is rejected safely", bad.status_code == 400)

    report = {"project": CONFIG["slug"], "title": CONFIG["title"], "checks": len(checks),
              "status": "passed", "job_id": job_id, "metrics": state["metrics"],
              "prediction": state["prediction"], "pdf_bytes": len(pdf.data), "model_bytes": len(model.data)}
    destination = os.environ.get("SMOKE_REPORT")
    if destination:
        Path(destination).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("SMOKE_RESULT " + json.dumps(report, default=str))


if __name__ == "__main__":
    main()
