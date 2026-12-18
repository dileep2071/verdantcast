"""Flask application factory for a standalone local AI project."""
from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from werkzeug.utils import secure_filename

from project_config import CONFIG
from ml_pipeline import (DatasetError, column_metadata, execute_training, extract_dataset,
                         extract_image_features, sha256_file)

ROOT = Path(__file__).resolve().parent
INSTANCE = ROOT / "instance"
BUNDLED_ZIP = ROOT / "data" / CONFIG["dataset_zip"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect_db(app: Flask) -> sqlite3.Connection:
    connection = sqlite3.connect(app.config["DATABASE"], timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def init_db(app: Flask) -> None:
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    with connect_db(app) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            original_name TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            asset_dir TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            columns_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL REFERENCES datasets(id),
            user_name TEXT NOT NULL DEFAULT '',
            site_label TEXT NOT NULL DEFAULT '',
            features_json TEXT NOT NULL,
            target TEXT NOT NULL,
            input_json TEXT NOT NULL,
            status TEXT NOT NULL,
            stage INTEGER NOT NULL DEFAULT -1,
            message TEXT NOT NULL DEFAULT '',
            metrics_json TEXT,
            model_path TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL UNIQUE REFERENCES jobs(id),
            dataset_id TEXT NOT NULL REFERENCES datasets(id),
            user_name TEXT NOT NULL DEFAULT '',
            site_label TEXT NOT NULL DEFAULT '',
            prediction_label TEXT NOT NULL,
            prediction_raw TEXT NOT NULL,
            confidence REAL,
            metrics_json TEXT NOT NULL,
            features_json TEXT NOT NULL,
            input_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at DESC);
        """)


def get_dataset(app: Flask, dataset_id: str) -> sqlite3.Row:
    with connect_db(app) as db:
        row = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
    if row is None:
        abort(404, "Dataset not found. Upload a dataset first.")
    return row


def get_job(app: Flask, job_id: str) -> sqlite3.Row:
    with connect_db(app) as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        abort(404, "Processing job not found.")
    return row


def job_dir(app: Flask, job_id: str) -> Path:
    # IDs are generated server-side; this also protects direct URL manipulation.
    if not job_id.isalnum() or len(job_id) > 40:
        abort(404)
    return Path(app.config["INSTANCE_DIR"]) / "jobs" / job_id


def read_state(app: Flask, job_id: str) -> dict:
    path = job_dir(app, job_id) / "state.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    row = get_job(app, job_id)
    return {"job_id": job_id, "status": row["status"], "stage": row["stage"],
            "detail": row["message"], "error": None}


def write_state(app: Flask, job_id: str, **updates) -> dict:
    directory = job_dir(app, job_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "state.json"
    if path.exists():
        state = read_state(app, job_id)
    else:
        state = {"job_id": job_id, "status": "queued", "stage": -1, "detail": "", "error": None}
    state.update(updates)
    state["updated_at"] = utcnow()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, default=str), encoding="utf-8")
    temporary.replace(path)
    return state


def bundled_summary() -> dict:
    import zipfile
    fallback = {"rows": CONFIG["rows"], "columns": len(CONFIG["features"]) + 4,
                "target_distribution": {}, "synthetic": True}
    if not BUNDLED_ZIP.exists():
        return fallback
    try:
        with zipfile.ZipFile(BUNDLED_ZIP) as archive:
            return json.loads(archive.read("validation_summary.json").decode("utf-8"))
    except (OSError, KeyError, json.JSONDecodeError, zipfile.BadZipFile):
        return fallback


def default_selection(columns: list[str], metadata: dict) -> tuple[list[str], str, dict]:
    configured = [f["name"] for f in CONFIG["features"]]
    ignored = {"record_id", "observed_at", "zone", "tile_id"}
    eligible = [c for c in columns if c not in ignored]
    features = [name for name in configured if name in eligible]
    for name in eligible:
        if len(features) >= 10:
            break
        if name not in features and name != CONFIG["target"]["name"]:
            features.append(name)
    if len(features) < 10:
        # Upload validation normally prevents this; retain a clear error for old DBs.
        raise DatasetError("The dataset needs at least ten usable input columns plus a target.")
    features = features[:10]
    target = CONFIG["target"]["name"] if CONFIG["target"]["name"] in columns else columns[-1]
    if target in features:
        replacement = next((c for c in eligible if c not in features and c != target), None)
        if replacement:
            features[-1] = replacement
    configured_defaults = {f["name"]: f["default"] for f in CONFIG["features"]}
    values = {}
    for name in features:
        info = metadata.get(name, {})
        if name in configured_defaults:
            values[name] = configured_defaults[name]
        elif info.get("numeric"):
            values[name] = info.get("median") if info.get("median") is not None else info.get("min", 0)
        else:
            values[name] = info.get("top", "")
    return features, target, values


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_path=str(INSTANCE), instance_relative_config=True)
    INSTANCE.mkdir(parents=True, exist_ok=True)
    secret_file = INSTANCE / ".secret_key"
    if os.environ.get("SECRET_KEY"):
        secret = os.environ["SECRET_KEY"]
    elif secret_file.exists():
        secret = secret_file.read_text(encoding="utf-8").strip()
    else:
        secret = secrets.token_hex(32)
        secret_file.write_text(secret, encoding="utf-8")
        try:
            secret_file.chmod(0o600)
        except OSError:
            pass
    app.config.update(
        SECRET_KEY=secret,
        DATABASE=str(INSTANCE / "results.db"),
        INSTANCE_DIR=str(INSTANCE),
        MAX_CONTENT_LENGTH=30 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=False,  # local HTTP; set True behind HTTPS
        PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
        JSON_SORT_KEYS=False,
    )
    if test_config:
        app.config.update(test_config)
    init_db(app)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @app.context_processor
    def globals_for_templates():
        return {"config": CONFIG, "csrf_token": lambda: session.setdefault("_csrf", secrets.token_urlsafe(24)),
                "bundled_summary": bundled_summary()}

    @app.before_request
    def csrf_protect():
        if request.method == "POST":
            expected = session.get("_csrf", "")
            supplied = request.form.get("csrf_token", "")
            if not expected or not supplied or not secrets.compare_digest(expected, supplied):
                abort(400, "Your form session expired. Go back, refresh the page and try again.")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; "
            "font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'")
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.template_filter("number")
    def number_filter(value, digits=2):
        try:
            return f"{float(value):,.{int(digits)}f}"
        except (TypeError, ValueError):
            return "—"

    @app.template_filter("percent")
    def percent_filter(value, digits=1):
        try:
            return f"{float(value) * 100:.{int(digits)}f}%"
        except (TypeError, ValueError):
            return "—"

    @app.get("/")
    def home():
        return render_template("home.html", summary=bundled_summary())

    @app.get("/studio")
    def studio():
        return render_template("upload.html", summary=bundled_summary())

    @app.get("/dataset/bundled/download")
    def download_bundled():
        if not BUNDLED_ZIP.exists():
            abort(404, "Bundled dataset is missing.")
        return send_file(BUNDLED_ZIP, as_attachment=True, download_name=CONFIG["dataset_zip"])

    @app.post("/upload")
    def upload():
        dataset_id = uuid.uuid4().hex[:16]
        destination = INSTANCE / "datasets" / dataset_id
        temporary = None
        try:
            if request.form.get("use_bundled"):
                if not BUNDLED_ZIP.exists():
                    raise DatasetError("The bundled dataset is missing from this project folder.")
                source = BUNDLED_ZIP
                original_name = CONFIG["dataset_zip"]
            else:
                uploaded = request.files.get("dataset_file")
                if uploaded is None or not uploaded.filename:
                    raise DatasetError("Choose a CSV or ZIP dataset to upload.")
                filename = secure_filename(uploaded.filename)
                if not filename or Path(filename).suffix.lower() not in {".csv", ".zip"}:
                    raise DatasetError("Only .csv and .zip dataset files are accepted.")
                temporary = INSTANCE / "uploads" / f"{dataset_id}_{filename}"
                temporary.parent.mkdir(parents=True, exist_ok=True)
                uploaded.save(temporary)
                source = temporary
                original_name = filename
            selected, frame, asset_dir = extract_dataset(source, destination)
            metadata = column_metadata(frame)
            digest = sha256_file(selected)
            with connect_db(app) as db:
                db.execute("INSERT INTO datasets (id,original_name,stored_path,asset_dir,sha256,row_count,columns_json,created_at) VALUES (?,?,?,?,?,?,?,?)",
                           (dataset_id, original_name, str(selected), str(asset_dir), digest, len(frame), json.dumps(metadata), utcnow()))
            session["last_dataset"] = dataset_id
            return redirect(url_for("configure", dataset_id=dataset_id))
        except DatasetError as exc:
            shutil.rmtree(destination, ignore_errors=True)
            flash(str(exc), "error")
            return render_template("upload.html", summary=bundled_summary()), 400
        except Exception:
            app.logger.exception("Dataset upload failed")
            shutil.rmtree(destination, ignore_errors=True)
            flash("The dataset could not be read. Check that it is a valid CSV/ZIP and try again.", "error")
            return render_template("upload.html", summary=bundled_summary()), 400
        finally:
            if temporary and temporary.exists():
                temporary.unlink()

    @app.get("/dataset/<dataset_id>/csv")
    def download_dataset(dataset_id):
        row = get_dataset(app, dataset_id)
        return send_file(row["stored_path"], as_attachment=True, download_name="uploaded_dataset.csv")

    @app.get("/configure/<dataset_id>")
    def configure(dataset_id):
        row = get_dataset(app, dataset_id)
        try:
            metadata = json.loads(row["columns_json"])
            columns = list(metadata.keys())
            features, target, values = default_selection(columns, metadata)
        except (json.JSONDecodeError, DatasetError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("studio"))
        return render_template("configure.html", dataset=row, metadata=metadata, columns=columns,
                               default_features=features, default_target=target, initial_values=values)

    @app.post("/train")
    def train():
        dataset_id = request.form.get("dataset_id", "")
        row = get_dataset(app, dataset_id)
        features = [request.form.get(f"feature_{i}", "") for i in range(1, 11)]
        target = request.form.get("target", "")
        if len(set(features)) != 10 or any(not name for name in features):
            flash("Select exactly ten different feature columns before training.", "error")
            return redirect(url_for("configure", dataset_id=dataset_id))
        if not target or target in features:
            flash("Choose a target that is different from all ten input features.", "error")
            return redirect(url_for("configure", dataset_id=dataset_id))
        job_id = uuid.uuid4().hex[:20]
        input_values = {name: request.form.get(f"value_{i}", "") for i, name in enumerate(features, start=1)}
        image_path = None
        if CONFIG.get("multimodal"):
            image = request.files.get("satellite_image")
            if image and image.filename:
                filename = secure_filename(image.filename)
                if Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    flash("Satellite image must be PNG or JPEG.", "error")
                    return redirect(url_for("configure", dataset_id=dataset_id))
                image_path = INSTANCE / "uploads" / f"{job_id}_{filename}"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(image_path)
                try:
                    image_values = extract_image_features(image_path, CONFIG)
                    for name, value in image_values.items():
                        if name in input_values:
                            input_values[name] = value
                except Exception:
                    image_path.unlink(missing_ok=True)
                    flash("The satellite image could not be read. Try a valid PNG or JPEG.", "error")
                    return redirect(url_for("configure", dataset_id=dataset_id))
        user_name = request.form.get("user_name", "")[:120]
        site_label = request.form.get("site_label", "")[:160]
        payload = {"dataset_id": dataset_id, "features": features, "target": target,
                   "input_values": input_values, "user_name": user_name, "site_label": site_label,
                   "image_path": str(image_path) if image_path else None}
        directory = job_dir(app, job_id)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "input.json").write_text(json.dumps(payload), encoding="utf-8")
        write_state(app, job_id, status="queued", stage=-1,
                    detail="Waiting for the local training worker", error=None)
        with connect_db(app) as db:
            db.execute("INSERT INTO jobs (id,dataset_id,user_name,site_label,features_json,target,input_json,status,stage,message,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (job_id, dataset_id, user_name, site_label, json.dumps(features), target,
                        json.dumps(input_values), "queued", -1, "Waiting for worker", utcnow(), utcnow()))
        thread = threading.Thread(target=_run_job, args=(app, job_id),
                                  name=f"training-{CONFIG['slug']}-{job_id}", daemon=True)
        thread.start()
        return redirect(url_for("processing", job_id=job_id))

    @app.get("/processing/<job_id>")
    def processing(job_id):
        row = get_job(app, job_id)
        state = read_state(app, job_id)
        return render_template("processing.html", job=row, state=state)

    @app.get("/api/jobs/<job_id>")
    def job_api(job_id):
        row = get_job(app, job_id)
        state = read_state(app, job_id)
        current = int(state.get("stage", row["stage"]))
        status = state.get("status", row["status"])
        stages = []
        for index, label in enumerate(CONFIG["stages"]):
            if status == "complete" or index < current:
                stage_status = "complete"
            elif index == current and status == "error":
                stage_status = "error"
            elif index == current and status in {"running", "queued"}:
                stage_status = "running"
            else:
                stage_status = "pending"
            stages.append({"index": index, "label": label, "status": stage_status})
        return jsonify({"job_id": job_id, "status": status, "stage": current,
                        "detail": state.get("detail", row["message"]), "stages": stages,
                        "error": state.get("error"), "result_url": url_for("results", job_id=job_id) if status == "complete" else None,
                        "metrics": state.get("metrics"), "prediction": state.get("prediction")})

    @app.get("/results/<job_id>")
    def results(job_id):
        row = get_job(app, job_id)
        if row["status"] != "complete":
            return redirect(url_for("processing", job_id=job_id))
        with connect_db(app) as db:
            prediction = db.execute("SELECT * FROM predictions WHERE job_id=?", (job_id,)).fetchone()
        if prediction is None:
            abort(500, "The result record is missing. Run the training job again.")
        card_path = job_dir(app, job_id) / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
        return render_template("results.html", job=row, prediction_row=prediction,
                               metrics=json.loads(row["metrics_json"] or "{}"),
                               prediction=json.loads(prediction["prediction_raw"]), card=card)

    @app.get("/results/<job_id>/pdf")
    def result_pdf(job_id):
        row = get_job(app, job_id)
        if row["status"] != "complete":
            abort(409, "The report is ready after processing completes.")
        with connect_db(app) as db:
            prediction = db.execute("SELECT * FROM predictions WHERE job_id=?", (job_id,)).fetchone()
        card_path = job_dir(app, job_id) / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
        from pdf_reports import build_result_pdf
        path = build_result_pdf(job_dir(app, job_id) / "Prediction_Report.pdf", CONFIG, row, prediction, card)
        return send_file(path, as_attachment=True, download_name=f"{CONFIG['slug']}_prediction_report.pdf")

    @app.get("/results/<job_id>/model")
    def download_model(job_id):
        row = get_job(app, job_id)
        if row["status"] != "complete" or not row["model_path"]:
            abort(404)
        return send_file(row["model_path"], as_attachment=True, download_name=f"{CONFIG['slug']}_model.joblib")

    @app.get("/history")
    def history():
        with connect_db(app) as db:
            rows = db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 60").fetchall()
        return render_template("history.html", rows=rows)

    @app.get("/health")
    def health():
        with connect_db(app) as db:
            count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        return jsonify({"status": "ok", "project": CONFIG["slug"], "local_predictions": count,
                        "synthetic_demo": True, "server": "Flask local"})

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(413)
    @app.errorhandler(500)
    def error_page(error):
        code = getattr(error, "code", 500)
        message = getattr(error, "description", "Something went wrong. Please try again.")
        if code == 413:
            message = "The upload is larger than 30 MB. Choose a smaller dataset."
        return render_template("error.html", code=code, message=message), code

    return app


def _run_job(app: Flask, job_id: str) -> None:
    """Background worker; every stage update corresponds to real work."""
    with app.app_context():
        directory = job_dir(app, job_id)
        image_path = None
        try:
            payload = json.loads((directory / "input.json").read_text(encoding="utf-8"))
            dataset = get_dataset(app, payload["dataset_id"])
            image_path = payload.get("image_path")
            write_state(app, job_id, status="running", stage=0, detail="Starting secure local training")
            with connect_db(app) as db:
                db.execute("UPDATE jobs SET status='running',stage=0,message=?,updated_at=? WHERE id=?",
                           ("Starting secure local training", utcnow(), job_id))

            def progress(index, detail):
                write_state(app, job_id, status="running", stage=index, detail=detail)
                with connect_db(app) as db:
                    db.execute("UPDATE jobs SET status='running',stage=?,message=?,updated_at=? WHERE id=?",
                               (index, detail, utcnow(), job_id))

            result = execute_training(dataset["stored_path"], payload["features"], payload["target"],
                                      payload["input_values"], CONFIG, directory, progress=progress)
            prediction = result["prediction"]
            raw = prediction.get("raw", prediction.get("value", ""))
            confidence = prediction.get("confidence")
            with connect_db(app) as db:
                db.execute("UPDATE jobs SET status='complete',stage=9,message=?,metrics_json=?,model_path=?,updated_at=? WHERE id=?",
                           ("Result committed to SQLite", json.dumps(result["metrics"]), result["model_path"], utcnow(), job_id))
                db.execute("INSERT INTO predictions (job_id,dataset_id,user_name,site_label,prediction_label,prediction_raw,confidence,metrics_json,features_json,input_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (job_id, payload["dataset_id"], payload["user_name"], payload["site_label"], prediction["label"],
                            json.dumps(prediction), confidence, json.dumps(result["metrics"]), json.dumps(payload["features"]),
                            json.dumps(payload["input_values"]), utcnow()))
            write_state(app, job_id, status="complete", stage=9, detail="Prediction and SQL result are ready",
                        error=None, metrics=result["metrics"], prediction=prediction,
                        result_url=f"/results/{job_id}")
        except Exception as exc:
            app.logger.exception("Training job %s failed", job_id)
            message = str(exc) if isinstance(exc, DatasetError) else "Training could not complete. Check the dataset and try again; see server log for technical details."
            write_state(app, job_id, status="error", detail=message, error=message)
            with connect_db(app) as db:
                db.execute("UPDATE jobs SET status='error',message=?,updated_at=? WHERE id=?", (message, utcnow(), job_id))
        finally:
            # Keep the optional image for auditability only until the job finishes;
            # the derived values and model card retain the actual prediction inputs.
            if image_path:
                Path(image_path).unlink(missing_ok=True)


app = create_app()

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", CONFIG["port"])), debug=False)
