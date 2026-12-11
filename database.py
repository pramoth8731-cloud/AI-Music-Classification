"""MySQL persistence layer (upload history, results, model metrics, dataset records).

Connection settings come from the .env file (see .env.example).
"""
import json
import os
import re
from contextlib import contextmanager

try:
    import pymysql
    import pymysql.cursors
except ImportError:
    pymysql = None
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from src.config import CLASSES, DATASET_DIR, SUPPORTED_EXTENSIONS

DB_NAME = os.getenv("MYSQL_DATABASE", "ai_music_classification")
if not re.fullmatch(r"[A-Za-z0-9_]+", DB_NAME):
    raise ValueError("MYSQL_DATABASE may only contain letters, digits and underscores.")

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS uploads (
        id INT AUTO_INCREMENT PRIMARY KEY,
        filename VARCHAR(255) NOT NULL,
        stored_path VARCHAR(500) NOT NULL,
        file_size BIGINT,
        duration DOUBLE,
        sample_rate INT,
        uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB""",
    """CREATE TABLE IF NOT EXISTS classification_results (
        id INT AUTO_INCREMENT PRIMARY KEY,
        upload_id INT NOT NULL,
        knn_label VARCHAR(50), knn_confidence DOUBLE,
        rnn_label VARCHAR(50), rnn_confidence DOUBLE,
        final_label VARCHAR(50) NOT NULL, final_confidence DOUBLE,
        agreement TINYINT(1),
        probabilities LONGTEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (upload_id) REFERENCES uploads(id) ON DELETE CASCADE
    ) ENGINE=InnoDB""",
    """CREATE TABLE IF NOT EXISTS model_performance (
        id INT AUTO_INCREMENT PRIMARY KEY,
        model_name VARCHAR(20) NOT NULL,
        eval_level VARCHAR(20) NOT NULL,
        accuracy DOUBLE, precision_w DOUBLE, recall_w DOUBLE, f1_w DOUBLE,
        n_samples INT,
        details LONGTEXT,
        evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB""",
    """CREATE TABLE IF NOT EXISTS dataset_records (
        id INT AUTO_INCREMENT PRIMARY KEY,
        instrument VARCHAR(50) NOT NULL,
        filename VARCHAR(255) NOT NULL,
        file_path VARCHAR(500) NOT NULL UNIQUE,
        file_size BIGINT,
        source VARCHAR(100),
        added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB""",
]


def _config(with_db=True):
    cfg = {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "connect_timeout": 5,
        "charset": "utf8mb4",
    }
    if with_db:
        cfg["database"] = DB_NAME
    return cfg


@contextmanager
def _connection(with_db=True):
    if pymysql is None:
        raise RuntimeError("PyMySQL is not installed.")
    conn = pymysql.connect(**_config(with_db))
    try:
        yield conn
    finally:
        conn.close()


def _run(query, params=None, fetch=False, many=False):
    with _connection() as conn:
        cur = conn.cursor(pymysql.cursors.DictCursor)
        try:
            if many:
                cur.executemany(query, params)
            else:
                cur.execute(query, params or ())
            if fetch:
                return cur.fetchall()
            conn.commit()
            return cur.lastrowid
        finally:
            cur.close()


def init_database():
    """Create the database and all tables if they do not exist."""
    with _connection(with_db=False) as conn:
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        conn.commit()
        cur.close()
    with _connection() as conn:
        cur = conn.cursor()
        for stmt in SCHEMA:
            cur.execute(stmt)
        conn.commit()
        cur.close()


def check_connection():
    """Return (ok, message). Also makes sure the schema exists."""
    try:
        if pymysql is None:
            return False, "MySQL unavailable: PyMySQL is not installed"
        init_database()
        return True, f"Connected to MySQL database '{DB_NAME}'"
    except Exception as exc:
        return False, f"MySQL unavailable: {exc}"


# ---- uploads & results -----------------------------------------------------
def save_upload(filename, stored_path, file_size, duration, sample_rate):
    return _run("INSERT INTO uploads (filename, stored_path, file_size, duration, sample_rate) "
                "VALUES (%s,%s,%s,%s,%s)",
                (filename, str(stored_path), int(file_size), float(duration), int(sample_rate)))


def save_classification(upload_id, result):
    knn, rnn, final = result.get("knn") or {}, result.get("rnn") or {}, result["final"]
    probs = {"KNN": knn.get("probabilities"), "RNN": rnn.get("probabilities"),
             "Final": final["probabilities"]}
    agreement = result.get("agreement")
    return _run(
        "INSERT INTO classification_results (upload_id, knn_label, knn_confidence, rnn_label, "
        "rnn_confidence, final_label, final_confidence, agreement, probabilities) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (upload_id, knn.get("label"), knn.get("confidence"), rnn.get("label"), rnn.get("confidence"),
         final["label"], final["confidence"], None if agreement is None else int(agreement),
         json.dumps(probs)))


def get_history(limit=500, search=None, instrument=None, start_date=None, end_date=None):
    """Get classification history with optional text, instrument and date filters."""
    clauses = []
    params = []
    if search:
        clauses.append("(u.filename LIKE %s OR r.final_label LIKE %s)")
        term = f"%{search.strip()}%"
        params.extend([term, term])
    if instrument and instrument != "All":
        clauses.append("r.final_label = %s")
        params.append(instrument)
    if start_date:
        clauses.append("DATE(u.uploaded_at) >= %s")
        params.append(start_date)
    if end_date:
        clauses.append("DATE(u.uploaded_at) <= %s")
        params.append(end_date)

    query = (
        "SELECT r.id AS result_id, u.id AS upload_id, u.filename, u.file_size, u.duration, "
        "u.sample_rate, u.uploaded_at, r.knn_label, r.knn_confidence, r.rnn_label, "
        "r.rnn_confidence, r.final_label, r.final_confidence, r.agreement "
        "FROM uploads u LEFT JOIN classification_results r ON r.upload_id = u.id"
    )
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY u.id DESC LIMIT %s"
    params.append(max(1, int(limit)))
    return _run(query, tuple(params), fetch=True)


def delete_history_record(upload_id):
    _run("DELETE FROM uploads WHERE id = %s", (int(upload_id),))


def clear_history():
    _run("DELETE FROM uploads")


# ---- model performance -----------------------------------------------------
def save_model_metrics(model_name, level, m):
    return _run(
        "INSERT INTO model_performance (model_name, eval_level, accuracy, precision_w, recall_w, "
        "f1_w, n_samples, details) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
        (model_name, level, m["accuracy"], m["precision_weighted"], m["recall_weighted"],
         m["f1_weighted"], m["n_samples"],
         json.dumps({"per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"]})))


def get_model_performance():
    return _run("SELECT id, model_name, eval_level, accuracy, precision_w, recall_w, f1_w, "
                "n_samples, evaluated_at FROM model_performance ORDER BY id DESC", fetch=True)


# ---- dataset records -------------------------------------------------------
def add_dataset_record(instrument, filename, file_path, file_size, source="app upload"):
    return _run("INSERT IGNORE INTO dataset_records (instrument, filename, file_path, file_size, source) "
                "VALUES (%s,%s,%s,%s,%s)",
                (instrument, filename, str(file_path), int(file_size), source))


def get_dataset_records(instrument=None):
    if instrument and instrument != "All":
        return _run("SELECT * FROM dataset_records WHERE instrument=%s ORDER BY id DESC",
                    (instrument,), fetch=True)
    return _run("SELECT * FROM dataset_records ORDER BY id DESC", fetch=True)


def delete_dataset_record(record_id, delete_file=False):
    rows = _run("SELECT file_path FROM dataset_records WHERE id=%s", (int(record_id),), fetch=True)
    if rows and delete_file:
        path = DATASET_DIR / rows[0]["file_path"]
        if path.exists() and DATASET_DIR.resolve() in path.resolve().parents:
            path.unlink()
    _run("DELETE FROM dataset_records WHERE id=%s", (int(record_id),))


def sync_dataset_records():
    """Make dataset_records match the files on disk. Returns (added, removed)."""
    on_disk = {}
    for cls in CLASSES:
        folder = DATASET_DIR / cls
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                on_disk[p.relative_to(DATASET_DIR).as_posix()] = (cls, p.name, p.stat().st_size)
    existing = {r["file_path"]: r["id"] for r in _run("SELECT id, file_path FROM dataset_records", fetch=True)}
    new_rows = [(cls, name, rel, size, "folder scan") for rel, (cls, name, size) in on_disk.items()
                if rel not in existing]
    if new_rows:
        _run("INSERT IGNORE INTO dataset_records (instrument, filename, file_path, file_size, source) "
             "VALUES (%s,%s,%s,%s,%s)", new_rows, many=True)
    stale = [(rid,) for rel, rid in existing.items() if rel not in on_disk]
    if stale:
        _run("DELETE FROM dataset_records WHERE id=%s", stale, many=True)
    return len(new_rows), len(stale)


def get_stats():
    q = lambda t: _run(f"SELECT COUNT(*) AS n FROM {t}", fetch=True)[0]["n"]
    agreement = _run(
        "SELECT COUNT(*) AS n FROM classification_results WHERE agreement=1",
        fetch=True,
    )[0]["n"]
    avg_confidence = _run(
        "SELECT COALESCE(AVG(final_confidence), 0) AS value "
        "FROM classification_results",
        fetch=True,
    )[0]["value"]
    return {"uploads": q("uploads"), "results": q("classification_results"),
            "dataset_records": q("dataset_records"), "agreements": agreement,
            "average_confidence": float(avg_confidence)}
