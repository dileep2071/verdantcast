"""Portable ReportLab documents; no browser or internet connection required."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def clean(value) -> str:
    if value is None:
        return "—"
    text = str(value)
    return unicodedata.normalize("NFKD", text).encode("ascii", "replace").decode("ascii")


def para(value, style):
    return Paragraph(escape(clean(value)).replace("\n", "<br/>"), style)


def styles_for(config):
    base = getSampleStyleSheet()
    accent = colors.HexColor(config["colors"]["accent"])
    dark = colors.HexColor(config["colors"]["bg"])
    return {
        "title": ParagraphStyle("ProjectTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=19,
                                leading=23, textColor=dark, alignment=TA_LEFT, spaceAfter=8),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontSize=10, leading=14,
                                   textColor=colors.HexColor(config["colors"]["muted"]), spaceAfter=12),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14,
                             leading=18, textColor=dark, spaceBefore=10, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                             leading=14, textColor=accent, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=9, leading=13, spaceAfter=6),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontSize=7.5, leading=10,
                                textColor=colors.HexColor("#56616b")),
        "prediction": ParagraphStyle("Prediction", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17,
                                     leading=21, textColor=accent, alignment=TA_CENTER),
    }


def table(data, widths=None, header=True, font_size=8):
    converted = []
    for row in data:
        converted.append([para(cell, ParagraphStyle("cell", fontName="Helvetica", fontSize=font_size,
                                                       leading=font_size + 3, textColor=colors.HexColor("#24313b")))
                          for cell in row])
    result = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7dee2")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9f0f2")),
                     ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17252d"))]
    result.setStyle(TableStyle(commands))
    return result


def footer(canvas, doc, config):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(config["colors"]["accent"]))
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#65737b"))
    canvas.drawString(18 * mm, 9 * mm, clean(config["short"]) + " · Synthetic educational demonstration")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_result_pdf(path, config, job, prediction_row, card):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = styles_for(config)
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
                            topMargin=16 * mm, bottomMargin=20 * mm, title=clean(config["title"]))
    story = [para(config["title"], s["title"]), para(config["tagline"] + " · Live local prediction report", s["subtitle"])]
    hero = Path(__file__).resolve().parent / "static" / "images" / "hero.jpg"
    if hero.exists():
        story += [Image(str(hero), width=176 * mm, height=73 * mm), Spacer(1, 5 * mm)]
    story += [table([["SYNTHETIC DEMONSTRATION", clean(config["disclaimer"])]], widths=[45 * mm, 131 * mm], header=False), Spacer(1, 5 * mm)]
    prediction = json.loads(prediction_row["prediction_raw"])
    metrics = json.loads(job["metrics_json"] or "{}")
    story += [para("Prediction result", s["h1"]), Table([[para(prediction.get("label", prediction.get("raw", "—")), s["prediction"])]],
              colWidths=[176 * mm], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f4")),
              ("BOX", (0, 0), (-1, -1), 1, colors.HexColor(config["colors"]["accent"])),
              ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)])), Spacer(1, 4 * mm)]
    if prediction.get("probabilities"):
        story += [table([["Class", "Interpretation", "Probability"]] + [[p.get("class", ""), p.get("label", ""), f"{float(p.get('probability', 0)) * 100:.2f}%"] for p in prediction["probabilities"]], widths=[35 * mm, 91 * mm, 50 * mm]), Spacer(1, 3 * mm)]
    if "value" in prediction:
        story += [para(f"Approximate 95% residual interval: {prediction.get('interval_low', 0):,.2f} to {prediction.get('interval_high', 0):,.2f} {config['target'].get('unit', '')}. This is a model-error interval, not a guarantee.", s["body"])]
    info = [["Field", "Value"], ["Job ID", job["id"]], ["User reference", job["user_name"] or "Not supplied"],
            ["Site / scenario", job["site_label"] or "Not supplied"], ["Created (UTC)", job["created_at"]],
            ["Dataset SHA-256", card.get("dataset_sha256", "—")], ["Dataset rows", card.get("dataset_rows", "—")],
            ["Training rows", card.get("training_rows", "—")], ["Algorithm", config["model"]["label"]],
            ["Target", config["target"]["name"]]]
    story += [para("Run and model identity", s["h1"]), table(info, widths=[45 * mm, 131 * mm]), Spacer(1, 3 * mm)]
    metric_rows = [["Metric", "Value"]]
    labels = {"accuracy": "Accuracy", "precision_weighted": "Weighted precision", "recall_weighted": "Weighted recall",
              "f1_weighted": "Weighted F1", "roc_auc": "ROC-AUC", "mae": "MAE", "rmse": "RMSE", "r2": "R²",
              "cv_mean": "3-fold CV mean", "cv_std": "3-fold CV std", "train_rows": "Train rows", "test_rows": "Holdout rows"}
    for key, label in labels.items():
        if key in metrics and metrics[key] is not None:
            value = metrics[key]
            metric_rows.append([label, f"{value:.4f}" if isinstance(value, float) else str(value)])
    story += [para("Validation metrics", s["h1"]), table(metric_rows, widths=[85 * mm, 91 * mm]), Spacer(1, 3 * mm)]
    features = json.loads(job["features_json"])
    inputs = json.loads(job["input_json"])
    feature_rows = [["#", "Selected column", "Prediction value"]]
    for i, name in enumerate(features, 1):
        feature_rows.append([str(i), name, inputs.get(name, "—")])
    story += [PageBreak(), para("Ten selected inputs", s["h1"]), table(feature_rows, widths=[12 * mm, 85 * mm, 79 * mm]), Spacer(1, 3 * mm)]
    if metrics.get("confusion_matrix"):
        labels = metrics.get("class_labels", [])
        matrix = metrics["confusion_matrix"]
        cm_rows = [["Actual \\ predicted"] + labels] + [[labels[i] if i < len(labels) else str(i)] + [str(v) for v in row] for i, row in enumerate(matrix)]
        story += [para("Holdout confusion matrix", s["h1"]), table(cm_rows), Spacer(1, 3 * mm)]
    story += [para("Ten processing stages", s["h1"]), table([["#", "Stage"]] + [[str(i + 1), stage] for i, stage in enumerate(config["stages"])], widths=[12 * mm, 164 * mm]), Spacer(1, 3 * mm)]
    story += [para("Responsible use and limitations", s["h1"]), para(config["disclaimer"], s["body"]),
              para("The model was trained locally from the uploaded dataset. Metrics describe this synthetic/train-test run only; they do not establish real-world accuracy, causality or safety. No cloud service, live sensor feed or external API is used.", s["body"])]
    doc.build(story, onFirstPage=lambda c, d: footer(c, d, config), onLaterPages=lambda c, d: footer(c, d, config))
    return path


def build_document_pdf(path, config, doc_type, metrics=None):
    """Build Requirements.pdf, Installation_Guide.pdf or Project_Report.pdf."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = styles_for(config)
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
                            topMargin=16 * mm, bottomMargin=20 * mm, title=clean(config["title"] + " " + doc_type))
    story = [para(config["title"], s["title"]), para(doc_type.replace("_", " ") + " · " + config["short"], s["subtitle"])]
    story += [table([["IMPORTANT", "Synthetic educational project. " + config["disclaimer"]]], widths=[35 * mm, 141 * mm], header=False), Spacer(1, 4 * mm)]
    if doc_type == "Requirements":
        sections = [
            ("Software requirements", ["Python 3.11 or 3.12, 64-bit (Python 3.13 is also supported by the tested environment).", "Windows 10/11, macOS or a current Linux distribution.", "A modern local browser: Chrome, Edge, Firefox or Safari.", "No cloud account, API key, GPU, Docker or external database server is required."]),
            ("Python packages", ["Flask 3.1.x and Werkzeug 3.1.x", "NumPy 2.3.x and pandas 2.2.x", "scikit-learn 1.6.x and joblib 1.5.x", "ReportLab 4.5.x and Pillow 13.x", "Waitress 3.x for the optional Windows-friendly local server"]),
            ("Hardware and screen", ["4 GB RAM minimum; 8 GB recommended for neural-network projects.", "Approximately 2 GB free disk space for Python, packages and generated models.", "Designed for 1280×720 and larger desktop screens; responsive layouts also support tablet and mobile widths.", "Local ports 5001–5010 are used by default; change PORT if another program occupies one."]),
            ("Files included", ["app.py and run.py: Flask application and local server entry points.", "ml_pipeline.py: real preprocessing, training, validation and prediction.", "data/: the project-specific synthetic dataset ZIP and data dictionary.", "templates/ and static/: local cinematic UI, images, CSS and JavaScript.", "docs/: this document, installation guide and detailed project report.", "tests/smoke_test.py: repeatable end-to-end verification."])]
    elif doc_type == "Installation_Guide":
        sections = [
            ("Windows — recommended student setup", ["Install Python 3.12 64-bit from python.org and enable 'Add python.exe to PATH'.", "Open this project folder in File Explorer.", "Double-click setup_windows.bat once. It creates .venv and installs requirements.txt.", "Double-click start_windows.bat. Keep the black console window open.", "Open http://127.0.0.1:" + str(config["port"]) + " in the browser."]),
            ("Manual command alternative", ["py -3.12 -m venv .venv", ".venv\\Scripts\\python -m pip install -r requirements.txt", ".venv\\Scripts\\python run.py", "If py is unavailable, use python instead and verify python --version."]),
            ("macOS / Linux", ["python3 -m venv .venv", "source .venv/bin/activate", "python -m pip install -r requirements.txt", "python run.py"]),
            ("Using the application", ["Open Launch Studio and download or upload the included dataset ZIP.", "The app reads the CSV and creates ten feature dropdowns plus a target dropdown.", "Select ten different inputs, enter prediction values and your reference/site label.", "Choose Train & Predict. Watch the ten real processing stages.", "Open the result, download the PDF or model, and revisit History for SQLite records."]),
            ("Troubleshooting", ["Port busy: set PORT=5101 before running, or close the other local application.", "Python not recognized: reinstall Python with PATH enabled, then reopen the terminal.", "Package installation fails: upgrade pip with python -m pip install --upgrade pip and retry.", "Upload rejected: use at least 40 rows, 11 columns and a target with enough examples per class.", "Delete .venv and rerun setup if the virtual environment was moved from another computer."])]
    else:
        metric_text = "Run the app to generate a live holdout and 3-fold cross-validation report."
        if metrics:
            metric_text = "Bundled validation: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float) and k in {"accuracy", "f1_weighted", "roc_auc", "mae", "rmse", "r2", "cv_mean"})
        sections = [
            ("Abstract and objective", [config["tagline"], "This standalone Flask application demonstrates a complete local AI workflow: secure dataset ingestion, dynamic feature selection, preprocessing, domain feature fusion, model training, holdout evaluation, cross-validation, prediction, SQL persistence and PDF reporting.", metric_text]),
            ("Dataset and ethical boundary", ["The included dataset is deterministically generated synthetic data, not collected from real sensors, people, companies or satellites.", "Rows: " + str(config["rows"]) + ". Default inputs: 10. Target: " + config["target"]["name"] + " (" + config["target"]["kind"] + ").", "A small percentage of missing feature values is intentional and is handled by median/most-frequent imputation.", config["disclaimer"]]),
            ("Model and feature engineering", ["Algorithm: " + config["model"]["label"] + ".", "Task: " + config["model"]["task"] + ". The neural-network projects use a deep feedforward multilayer perceptron; this is not represented as an end-to-end CNN or LSTM.", "Three domain interactions are learned from the selected numeric columns: " + ", ".join(x["name"] for x in config["engineering"]) + ".", "Numeric features are median-imputed and standardized. Categorical features are most-frequent-imputed and one-hot encoded.", "Validation uses a 78% training and 22% holdout split, plus 3-fold cross-validation on the training partition."]),
            ("Ten processing stages", [f"{i+1}. {stage}" for i, stage in enumerate(config["stages"])]),
            ("Technology and reproducibility", ["Python, Flask, NumPy, pandas, scikit-learn, joblib, SQLite, ReportLab, Pillow and Waitress.", "Random seed 42 is used for model splitting/training; dataset generation seed: " + str(config["seed"]) + ".", "The model card JSON stores the exact feature list, target, dataset SHA-256, library versions, metrics and limitations.", "All browser assets are local. The application makes no external API calls."]),
            ("Limitations and future work", ["Synthetic relationships are designed for learning demonstrations and do not establish causal or real-world performance.", "A production system would need representative timestamped data, external validation, drift monitoring, security review and domain-expert approval.", "Possible extensions: temporal cross-validation, calibrated probabilities, explainability reports, role-based multi-user deployment and real sensor connectors."])]
    for heading, paragraphs in sections:
        story += [para(heading, s["h1"])]
        for text in paragraphs:
            story += [para(text, s["body"])]
        story += [Spacer(1, 2 * mm)]
    if doc_type == "Project_Report":
        story += [PageBreak(), para("Default input feature dictionary", s["h1"])]
        rows = [["Column", "Unit", "Description"]] + [[f["name"], f["unit"], f["description"]] for f in config["features"]]
        story += [table(rows, widths=[48 * mm, 25 * mm, 103 * mm], font_size=7)]
    doc.build(story, onFirstPage=lambda c, d: footer(c, d, config), onLaterPages=lambda c, d: footer(c, d, config))
    return path
