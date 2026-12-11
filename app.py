"""Flask application for the AI music instrument classifier."""
import base64
import csv
import io
import logging
import os
import secrets
import threading
import time
import uuid
from datetime import datetime
from functools import wraps
from pathlib import Path

import matplotlib.pyplot as plt
from flask import (
    Flask, Response, abort, flash, jsonify, redirect, render_template, request,
    send_from_directory, session, url_for,
)
from werkzeug.utils import secure_filename

import database as db
import evaluation as ev
import feature_extraction as fe
import prediction as pred
import train_knn
import train_rnn
from preprocessing import AudioError, load_audio
from src import visualization as viz
from src.config import (
    CLASSES, DATASET_DIR, RNN_HISTORY_PATH, UPLOADS_DIR,
)


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    MAX_CONTENT_LENGTH=100 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("RENDER", "").lower() == "true",
)

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
ALLOWED_EXTENSIONS = {".wav", ".mp3"}

_db_cache = {"checked_at": 0.0, "result": (False, "Database status not checked.")}
_db_lock = threading.Lock()
_training_lock = threading.Lock()
_training_state = {
    "running": False,
    "status": "idle",
    "progress": 0,
    "message": "",
    "error": None,
    "summaries": [],
    "updated_at": None,
}


def _csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.before_request
def validate_csrf_token():
    if request.method != "POST":
        return
    expected = session.get("_csrf_token")
    submitted = request.form.get("_csrf_token") or request.headers.get("X-CSRF-Token")
    if not expected or not submitted or not secrets.compare_digest(expected, submitted):
        abort(400, description="The form security token expired. Refresh the page and try again.")


@app.context_processor
def inject_template_helpers():
    return {
        "csrf_token": _csrf_token,
        "is_admin": bool(session.get("admin_authenticated")),
        "current_user": session.get("user_name"),
    }


def _database_status(force=False):
    now = time.monotonic()
    with _db_lock:
        if force or now - _db_cache["checked_at"] > 15:
            _db_cache["result"] = db.check_connection()
            _db_cache["checked_at"] = now
        return _db_cache["result"]


def _unique_path(folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    stem, suffix = path.stem, path.suffix
    index = 1
    while path.exists():
        path = folder / f"{stem}_{index}{suffix}"
        index += 1
    return path


def _figure_data_uri(fig):
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    finally:
        plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _dashboard_data():
    counts = fe.dataset_counts()
    metrics = ev.load_metrics()
    accuracy_values = [entry["file"]["accuracy"] for entry in metrics.values() if "file" in entry]
    best_accuracy = max(accuracy_values) if accuracy_values else None
    models = pred.available_models()
    database_ok, database_message = _database_status()
    stats, recent = None, []
    if database_ok:
        try:
            stats = db.get_stats()
            recent = db.get_history(8)
        except Exception as exc:
            logger.exception("Could not load dashboard data from MySQL")
            database_ok, database_message = False, f"MySQL query failed: {exc}"
    return {
        "counts": counts,
        "total_files": sum(counts.values()),
        "models": models,
        "best_accuracy": best_accuracy,
        "database_ok": database_ok,
        "database_message": database_message,
        "stats": stats,
        "recent": recent,
    }


def _training_snapshot():
    with _training_lock:
        return {
            **_training_state,
            "summaries": list(_training_state["summaries"]),
        }


def _update_training(**values):
    with _training_lock:
        _training_state.update(values)
        _training_state["updated_at"] = datetime.now().isoformat(timespec="seconds")


def _training_worker(which, max_files, epochs):
    summaries = []

    def feature_progress(index, total, filename):
        fraction = index / max(total, 1)
        upper_bound = 0.20 if which == "Both" else 0.35
        _update_training(
            status="running",
            progress=min(upper_bound, 0.05 + fraction * upper_bound),
            message=f"Extracting features: {index}/{total} ({filename})",
        )

    try:
        if which in ("KNN", "Both"):
            _update_training(status="running", progress=0.3 if which == "Both" else 0.4,
                             message="Training KNN with file-grouped cross-validation.")
            summary = train_knn.train(max_files or None, feature_progress)
            summaries.append(summary)
            _update_training(summaries=list(summaries),
                             progress=0.5 if which == "Both" else 1.0,
                             message="KNN training completed.")

        if which in ("RNN", "Both"):
            start = 0.5 if which == "Both" else 0.2
            span = 0.45 if which == "Both" else 0.75
            _update_training(status="running", progress=start,
                             message="Training the RNN model.")

            def epoch_progress(epoch, total, logs):
                _update_training(
                    status="running",
                    progress=min(start + span, start + span * epoch / max(total, 1)),
                    message=(f"RNN epoch {epoch}/{total} — "
                             f"loss {logs.get('loss', 0):.4f}, "
                             f"validation accuracy {logs.get('val_accuracy', 0):.3f}"),
                )

            summary = train_rnn.train(
                epochs, 32, max_files or None, feature_progress, epoch_progress,
            )
            summaries.append(summary)

        _update_training(status="completed", running=False, progress=1.0,
                         message="Training completed.", error=None,
                         summaries=list(summaries))
    except Exception as exc:
        logger.exception("Model training failed")
        _update_training(status="failed", running=False,
                         message="Training failed.", error=f"{exc.__class__.__name__}: {exc}",
                         summaries=list(summaries))


def _start_training(which, max_files, epochs):
    with _training_lock:
        if _training_state["running"]:
            return False
        _training_state.update({
            "running": True,
            "status": "running",
            "progress": 0,
            "message": "Preparing training job.",
            "error": None,
            "summaries": [],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        })
        thread = threading.Thread(
            target=_training_worker,
            args=(which, max_files, epochs),
            name="model-training",
            daemon=True,
        )
        thread.start()
        return True


def _render_classify_result(uploaded_name, stored_name, result, saved_message):
    data = result
    probabilities = {
        "KNN": data["knn"]["probabilities"] if data.get("knn") and "error" not in data["knn"] else None,
        "RNN": data["rnn"]["probabilities"] if data.get("rnn") and "error" not in data["rnn"] else None,
        "Final": data["final"]["probabilities"],
    }
    images = {
        "waveform": _figure_data_uri(viz.plot_waveform(data["raw"], data["processed"], data["sr"])),
        "features": _figure_data_uri(viz.plot_features(data["feature_matrix"], data["sr"])),
        "probabilities": _figure_data_uri(viz.plot_probabilities(probabilities)),
    }
    return render_template(
        "result.html",
        filename=uploaded_name,
        stored_name=stored_name,
        result=data,
        images=images,
        saved_message=saved_message,
        classes=CLASSES,
    )


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/api/status")
def api_status():
    database_ok, database_message = _database_status()
    return jsonify(
        models=pred.available_models(),
        database={"connected": database_ok, "message": database_message},
        training=_training_snapshot(),
    )


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_name") and not session.get("admin_authenticated"):
            return redirect(url_for("user_login"))
        return view(*args, **kwargs)
    return wrapped


@app.get("/")
@app.get("/dashboard")
@login_required
def home():
    return render_template("index.html", **_dashboard_data())


@app.route("/classify", methods=["GET", "POST"])
@login_required
def classify():
    if request.method == "GET":
        return render_template("classify.html", models=pred.available_models())

    if _training_snapshot()["running"]:
        flash("Classification is temporarily unavailable while models are being trained.", "warning")
        return redirect(url_for("classify"))

    uploaded = request.files.get("audio")
    if not uploaded or not uploaded.filename:
        flash("Choose an audio file to classify.", "error")
        return redirect(url_for("classify"))

    filename = secure_filename(uploaded.filename)
    if not filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        flash("Only WAV and MP3 audio files are supported.", "error")
        return redirect(url_for("classify"))

    stored = _unique_path(UPLOADS_DIR, f"{uuid.uuid4().hex}_{filename}")
    uploaded.save(stored)
    try:
        result = pred.predict_file(stored)
    except (AudioError, pred.ModelNotTrainedError) as exc:
        stored.unlink(missing_ok=True)
        flash(str(exc), "error")
        return redirect(url_for("classify"))
    except Exception as exc:
        stored.unlink(missing_ok=True)
        logger.exception("Unexpected classification error")
        flash(f"Classification failed: {exc.__class__.__name__}: {exc}", "error")
        return redirect(url_for("classify"))

    database_ok, database_message = _database_status()
    saved_message = "Result not saved because MySQL is offline."
    if database_ok:
        try:
            upload_id = db.save_upload(
                filename, stored.name, stored.stat().st_size,
                result["duration"], result["sr"],
            )
            db.save_classification(upload_id, result)
            saved_message = "Classification saved to MySQL history."
        except Exception as exc:
            logger.exception("Could not save classification to MySQL")
            saved_message = f"Classification succeeded, but MySQL could not save it: {exc}"
    else:
        logger.warning("MySQL is offline; classification was not saved: %s", database_message)

    return _render_classify_result(filename, stored.name, result, saved_message)


@app.get("/uploads/<path:filename>")
def uploaded_audio(filename):
    return send_from_directory(UPLOADS_DIR, filename, as_attachment=False)


@app.route("/evaluation", methods=["GET", "POST"])
@login_required
def evaluation():
    if request.method == "POST":
        try:
            ev.evaluate_all()
            flash("Evaluation completed using the held-out test files.", "success")
        except Exception as exc:
            logger.exception("Model evaluation failed")
            flash(f"Evaluation failed: {exc.__class__.__name__}: {exc}", "error")
        return redirect(url_for("evaluation"))

    level = request.args.get("level", "file")
    if level not in ("file", "segment"):
        level = "file"
    metrics = ev.load_metrics()
    rows, chart, confusion_images = [], {}, []
    if metrics:
        for name, entry in metrics.items():
            values = entry[level]
            rows.append({
                "model": name,
                "accuracy": values["accuracy"],
                "precision": values["precision_weighted"],
                "recall": values["recall_weighted"],
                "f1": values["f1_weighted"],
                "samples": values["n_samples"],
            })
            chart[name] = {
                "Accuracy": values["accuracy"],
                "Precision": values["precision_weighted"],
                "Recall": values["recall_weighted"],
                "F1-score": values["f1_weighted"],
            }
            confusion_images.append({
                "name": name,
                "image": _figure_data_uri(viz.plot_confusion_matrix(
                    values["confusion_matrix"], f"{name} — {level} level",
                )),
                "per_class": values["per_class"],
                "evaluated_at": entry["evaluated_at"],
                "n_test_files": entry["n_test_files"],
                "n_test_segments": entry["n_test_segments"],
            })

    metric_image = _figure_data_uri(viz.plot_metric_comparison(chart)) if chart else None
    history_image = None
    if RNN_HISTORY_PATH.exists():
        import json
        history_image = _figure_data_uri(viz.plot_training_history(json.loads(RNN_HISTORY_PATH.read_text())))
    knn_info = pred.load_knn() if pred.available_models()["KNN"] else None
    return render_template(
        "evaluation.html", metrics=metrics, rows=rows, level=level,
        metric_image=metric_image, confusion_images=confusion_images,
        history_image=history_image, knn_info=knn_info,
    )


@app.route("/dataset", methods=["GET", "POST"])
@login_required
def dataset():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "add":
            instrument = request.form.get("instrument", "")
            if instrument not in CLASSES:
                flash("Choose a valid instrument class.", "error")
                return redirect(url_for("dataset"))
            files = [f for f in request.files.getlist("audio_files") if f and f.filename]
            if not files:
                flash("Choose one or more WAV/MP3 files first.", "error")
                return redirect(url_for("dataset"))

            added, errors = 0, []
            for audio in files:
                filename = secure_filename(audio.filename)
                if not filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                    errors.append(f"{audio.filename}: unsupported file type")
                    continue
                destination = _unique_path(DATASET_DIR / instrument, filename)
                audio.save(destination)
                try:
                    load_audio(destination)
                except AudioError as exc:
                    destination.unlink(missing_ok=True)
                    errors.append(f"{filename}: {exc}")
                    continue
                added += 1
                database_ok, _ = _database_status()
                if database_ok:
                    try:
                        db.add_dataset_record(
                            instrument, destination.name,
                            destination.relative_to(DATASET_DIR).as_posix(),
                            destination.stat().st_size,
                        )
                    except Exception:
                        logger.exception("Could not register dataset file in MySQL: %s", destination.name)
                        errors.append(f"{filename}: added to disk but not registered in MySQL")

            if added:
                flash(f"Added {added} audio file(s) to {instrument}.", "success")
            for message in errors:
                flash(message, "warning")
            return redirect(url_for("dataset"))

        if action == "train":
            which = request.form.get("which", "")
            if which not in ("KNN", "RNN", "Both"):
                flash("Choose KNN, RNN, or both models to train.", "error")
                return redirect(url_for("dataset"))
            try:
                max_files = max(0, int(request.form.get("max_files", "0")))
                epochs = min(200, max(5, int(request.form.get("epochs", "60"))))
            except ValueError:
                flash("Training options must be valid whole numbers.", "error")
                return redirect(url_for("dataset"))
            if _start_training(which, max_files, epochs):
                flash(f"{which} training started. This page will show progress.", "success")
            else:
                flash("A training job is already running.", "warning")
            return redirect(url_for("dataset"))

        abort(400, description="Unknown dataset action.")

    files = []
    for instrument in CLASSES:
        folder = DATASET_DIR / instrument
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
                    files.append({
                        "instrument": instrument,
                        "name": path.name,
                        "rel_path": path.relative_to(DATASET_DIR).as_posix(),
                        "size": path.stat().st_size,
                    })
    return render_template(
        "dataset.html", counts=fe.dataset_counts(), files=files,
        classes=CLASSES, training=_training_snapshot(),
    )


@app.get("/api/training")
def api_training():
    return jsonify(_training_snapshot())


@app.get("/dataset/audio/<path:filename>")
def dataset_audio(filename):
    return send_from_directory(DATASET_DIR, filename, as_attachment=False)


@app.post("/dataset/delete")
@login_required
def dataset_delete():
    rel_path = request.form.get("rel_path", "").strip()
    target = (DATASET_DIR / rel_path).resolve()
    root = DATASET_DIR.resolve()
    if not rel_path or root not in target.parents or not target.is_file():
        flash("Invalid dataset file path.", "error")
        return redirect(url_for("dataset"))
    try:
        target.unlink()
        database_ok, _ = _database_status()
        if database_ok:
            db.sync_dataset_records()
        flash(f"Deleted sample song '{target.name}'.", "success")
    except Exception as exc:
        logger.exception("Could not delete dataset file")
        flash(f"Delete failed: {exc}", "error")
    return redirect(url_for("dataset"))


@app.route("/login", methods=["GET", "POST"])
def user_login():
    if session.get("user_name") or session.get("admin_authenticated"):
        return redirect(url_for("home"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        if len(username) < 2:
            flash("Enter a username (at least 2 characters).", "error")
            return redirect(url_for("user_login"))
        session["user_name"] = username
        flash(f"Signed in as {username}.", "success")
        return redirect(url_for("home"))
    return render_template("login.html")


@app.post("/logout")
def user_logout():
    session.pop("user_name", None)
    session.pop("admin_authenticated", None)
    flash("Signed out.", "success")
    return redirect(url_for("user_login"))


@app.route("/admin", methods=["GET", "POST"])
def admin_login():
    if session.get("admin_authenticated"):
        return redirect(url_for("admin_dashboard"))
    if request.method == "POST":
        password = request.form.get("password", "")
        if secrets.compare_digest(password, ADMIN_PASSWORD):
            session.clear()
            session["admin_authenticated"] = True
            session["user_name"] = "admin"
            _csrf_token()
            flash("Signed in to the Admin Dashboard.", "success")
            return redirect(url_for("admin_dashboard"))
        flash("Incorrect admin password.", "error")
    return render_template("admin_login.html")


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin_authenticated"):
            return redirect(url_for("admin_login"))
        return view(*args, **kwargs)
    return wrapped


@app.post("/admin/logout")
@admin_required
def admin_logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("home"))


@app.get("/admin/dashboard")
@admin_required
def admin_dashboard():
    section = request.args.get("section", "uploads")
    if section not in ("uploads", "results", "performance", "dataset"):
        section = "uploads"

    database_ok, database_message = _database_status()
    history, results, performance, records, stats = [], [], [], [], None
    search = request.args.get("search", "").strip()
    instrument = request.args.get("instrument", "All")
    start_date = request.args.get("start_date", "")
    end_date = request.args.get("end_date", "")

    if database_ok:
        try:
            stats = db.get_stats()
            if section == "uploads":
                history = db.get_history(500)
            elif section == "results":
                rows = db.get_history(
                    500, search=search, instrument=instrument,
                    start_date=start_date or None, end_date=end_date or None,
                )
                results = [row for row in rows if row["final_label"]]
            elif section == "performance":
                performance = db.get_model_performance()
            elif section == "dataset":
                records = db.get_dataset_records(instrument)
        except Exception as exc:
            logger.exception("Could not load Admin Dashboard data")
            database_ok, database_message = False, f"MySQL query failed: {exc}"

    return render_template(
        "admin.html", section=section, database_ok=database_ok,
        database_message=database_message, stats=stats, history=history,
        results=results, performance=performance, records=records,
        search=search, instrument=instrument, start_date=start_date,
        end_date=end_date, instruments=CLASSES,
        metrics=ev.load_metrics(),
    )


@app.post("/admin/delete-upload")
@admin_required
def admin_delete_upload():
    try:
        upload_id = int(request.form.get("upload_id", "0"))
        if upload_id < 1:
            raise ValueError
        db.delete_history_record(upload_id)
        flash(f"Upload record {upload_id} deleted.", "success")
    except ValueError:
        flash("Choose a valid upload record.", "error")
    except Exception as exc:
        logger.exception("Could not delete upload record")
        flash(f"Could not delete upload record: {exc}", "error")
    return redirect(url_for("admin_dashboard", section="uploads"))


@app.post("/admin/clear-history")
@admin_required
def admin_clear_history():
    if request.form.get("confirm") != "yes":
        flash("Confirm the history deletion before continuing.", "error")
    else:
        try:
            db.clear_history()
            flash("Upload and classification history cleared.", "success")
        except Exception as exc:
            logger.exception("Could not clear classification history")
            flash(f"Could not clear history: {exc}", "error")
    return redirect(url_for("admin_dashboard", section="uploads"))


@app.post("/admin/sync-dataset")
@admin_required
def admin_sync_dataset():
    try:
        added, removed = db.sync_dataset_records()
        flash(f"Dataset records synchronized: {added} added, {removed} stale records removed.", "success")
    except Exception as exc:
        logger.exception("Could not synchronize dataset records")
        flash(f"Dataset synchronization failed: {exc}", "error")
    return redirect(url_for("admin_dashboard", section="dataset"))


@app.post("/admin/delete-dataset")
@admin_required
def admin_delete_dataset():
    try:
        record_id = int(request.form.get("record_id", "0"))
        if record_id < 1:
            raise ValueError
        remove_file = request.form.get("delete_file") == "yes"
        db.delete_dataset_record(record_id, delete_file=remove_file)
        flash("Dataset record deleted." + (" Audio file removed." if remove_file else ""), "success")
    except ValueError:
        flash("Choose a valid dataset record.", "error")
    except Exception as exc:
        logger.exception("Could not delete dataset record")
        flash(f"Could not delete dataset record: {exc}", "error")
    return redirect(url_for("admin_dashboard", section="dataset"))


@app.get("/admin/results.csv")
@admin_required
def admin_results_csv():
    rows = db.get_history(
        500,
        search=request.args.get("search", "").strip(),
        instrument=request.args.get("instrument", "All"),
        start_date=request.args.get("start_date") or None,
        end_date=request.args.get("end_date") or None,
    )
    fields = [
        "result_id", "filename", "knn_label", "knn_confidence", "rnn_label",
        "rnn_confidence", "final_label", "final_confidence", "agreement", "uploaded_at",
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(row for row in rows if row["final_label"])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=classification-results.csv"},
    )


@app.errorhandler(400)
def bad_request(error):
    return render_template("error.html", code=400, message=error.description), 400


@app.errorhandler(404)
def not_found(error):
    return render_template("error.html", code=404, message="The page you requested was not found."), 404


@app.errorhandler(413)
def request_too_large(error):
    return render_template("error.html", code=413,
                           message="The upload exceeds the 100 MB limit."), 413


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
