"""AI-Based Instrumental Music Classification System - Streamlit dashboard.

Run with:  streamlit run app.py
"""
import os
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import database as db
import evaluation as ev
import feature_extraction as fe
import prediction as pred
from preprocessing import AudioError, load_audio
from src import visualization as viz
from src.config import CLASSES, DATASET_DIR, RNN_HISTORY_PATH, UPLOADS_DIR

st.set_page_config(page_title="AI Music Classification", page_icon="🎼", layout="wide")

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 82% 0%, rgba(0, 200, 245, .12), transparent 36%),
        linear-gradient(145deg, #0b1020 0%, #0a0e18 58%, #080b13 100%);
    color: #f3f6fb;
}
.stApp section[data-testid="stMain"] p {
    color: #bdc7d7 !important;
}
.stApp section[data-testid="stMain"] button p {
    color: inherit !important;
}
.stApp section[data-testid="stMain"] [data-testid="stCaptionContainer"],
.stApp section[data-testid="stMain"] [data-testid="stWidgetLabel"],
.stApp section[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
.stApp section[data-testid="stMain"] [data-testid="stMetricLabel"],
.stApp section[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #d7dfeb;
}
.stApp section[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color: #8f9db2;
}
.stApp section[data-testid="stMain"] input,
.stApp section[data-testid="stMain"] textarea,
.stApp section[data-testid="stMain"] [data-baseweb="select"] > div {
    color: #f3f6fb;
    background-color: #121a2b;
}
.stApp section[data-testid="stMain"] input::placeholder,
.stApp section[data-testid="stMain"] textarea::placeholder {
    color: #8290a5;
    opacity: 1;
}
.stApp section[data-testid="stMain"] [data-testid="stAlert"] {
    color: #e6edf7;
}
.block-container {
    max-width: 1320px;
    padding-top: 2.4rem;
    padding-bottom: 3.5rem;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080c15 0%, #0b1220 60%, #0c1723 100%);
    border-right: 1px solid rgba(148, 163, 184, .14);
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #e8eef8;
}
section[data-testid="stSidebar"] button {
    color: #f3f6fb !important;
    background: #111a2a !important;
    border: 1px solid rgba(148, 163, 184, .2) !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, .16);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 11px;
    padding: 8px 11px;
    margin: 3px 0;
    color: #c4cfdf;
    transition: background .2s ease, color .2s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(0, 200, 245, .12);
    border-left: 3px solid #00c8f5;
    color: #ffffff;
}
h1, h2, h3 {
    color: #f3f6fb;
    letter-spacing: -.45px;
}
h1 { font-weight: 760; }
h2, h3 { margin-top: .5rem; }
.card {
    background: linear-gradient(145deg, rgba(20, 30, 48, .96), rgba(15, 23, 38, .96));
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 18px;
    padding: 21px 23px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, .22);
    height: 100%;
    min-height: 118px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.card-label {
    color: #93a2b8;
    font-size: .78rem;
    text-transform: uppercase;
    letter-spacing: 1.15px;
    font-weight: 700;
}
.card-value {
    color: #f6f9ff;
    font-size: 1.75rem;
    font-weight: 800;
    margin: 5px 0 3px 0;
}
.card-sub { color: #91a0b5; font-size: .82rem; }
.hero {
    background:
        radial-gradient(ellipse at 90% 10%, rgba(0, 200, 245, .28), transparent 35%),
        linear-gradient(120deg, #101a2d 0%, #13263a 55%, #102c3c 100%);
    border: 1px solid rgba(0, 200, 245, .28);
    border-radius: 20px;
    padding: 28px 32px;
    margin: 8px 0 18px 0;
    box-shadow: 0 18px 46px rgba(0, 0, 0, .28);
}
.hero-label { color: #56d8f6; font-size: .82rem; text-transform: uppercase; letter-spacing: 1.5px; }
.hero-value { color: #fff; font-size: 2.75rem; font-weight: 850; line-height: 1.12; }
.hero-sub { color: #d2deed; margin-top: 7px; }
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 700;
    vertical-align: middle;
}
.badge-ok { background: rgba(34, 197, 94, .13); color: #86efac; border: 1px solid rgba(34, 197, 94, .32); }
.badge-warn { background: rgba(245, 158, 11, .13); color: #fcd34d; border: 1px solid rgba(245, 158, 11, .32); }
.badge-bad { background: rgba(248, 113, 113, .13); color: #fca5a5; border: 1px solid rgba(248, 113, 113, .32); }
.step {
    background: linear-gradient(145deg, rgba(20, 30, 48, .94), rgba(15, 23, 38, .94));
    border: 1px solid rgba(148, 163, 184, .15);
    border-radius: 14px;
    padding: 12px 14px;
    min-height: 62px;
    font-size: .86rem;
    color: #aebbd0;
    box-shadow: 0 6px 18px rgba(0, 0, 0, .16);
}
.step b { color: #00c8f5; }
.stTabs [data-baseweb="tab"] {
    color: #9eacc0;
    font-weight: 650;
}
.stTabs [aria-selected="true"] {
    color: #47d5f4;
}
div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    border: 1px solid rgba(148, 163, 184, .17);
    border-radius: 14px;
    overflow: hidden;
    background: #111a2a;
}
div[data-testid="stFileUploader"] section {
    background: rgba(17, 26, 42, .78);
    border: 1.5px dashed rgba(0, 200, 245, .48);
    border-radius: 16px;
}
div[data-testid="stButton"] button {
    border-radius: 11px;
    font-weight: 700;
    min-height: 42px;
    color: #eaf2fb;
    border: 1px solid rgba(148, 163, 184, .24);
    background: #152034;
    transition: transform .18s ease, border-color .18s ease, background .18s ease;
}
div[data-testid="stButton"] button:hover {
    border-color: rgba(0, 200, 245, .62);
    background: #1a2a40;
    transform: translateY(-1px);
}
div[data-testid="stButton"] button[kind="primary"] {
    color: #06121a;
    background: #00c8f5;
    border-color: #00c8f5;
    box-shadow: 0 8px 24px rgba(0, 200, 245, .2);
}
[data-testid="stHeader"] {
    background: rgba(8, 12, 21, .78);
}
[data-testid="stMetric"] {
    background: rgba(20, 30, 48, .78);
    border: 1px solid rgba(148, 163, 184, .14);
    border-radius: 14px;
    padding: 14px 16px;
}
@media (max-width: 900px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .hero-value { font-size: 2.15rem; }
}
</style>
""", unsafe_allow_html=True)

PAGES = ["Dashboard", "Classify Audio", "Model Evaluation", "Dataset Manager", "Admin Dashboard"]
ICONS = {"Dashboard": "📊", "Classify Audio": "🎧", "Model Evaluation": "📈",
         "Dataset Manager": "🗂️", "Admin Dashboard": "🛡️"}
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def _db_status():
    return db.check_connection()


def db_ok():
    return _db_status()[0]


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def card(label, value, sub=""):
    st.markdown(f'<div class="card"><div class="card-label">{label}</div>'
                f'<div class="card-value">{value}</div><div class="card-sub">{sub}</div></div>',
                unsafe_allow_html=True)


def badge(text, kind="ok"):
    return f'<span class="badge badge-{kind}">{text}</span>'


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def unique_path(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    n = 1
    while path.exists():
        path = folder / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    return path


def best_file_accuracy(metrics):
    vals = [m["file"]["accuracy"] for m in metrics.values() if "file" in m]
    return max(vals) if vals else None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🎼 AI Music Classifier")
    st.caption("Instrument recognition with KNN & RNN")
    page = st.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}",
                    label_visibility="collapsed")
    st.divider()
    models_ready = pred.available_models()
    for name, ok in models_ready.items():
        st.markdown(f"{name} model: " + (badge("trained") if ok else badge("not trained", "warn")),
                    unsafe_allow_html=True)
    ok, msg = _db_status()
    st.markdown("MySQL: " + (badge("connected") if ok else badge("offline", "bad")), unsafe_allow_html=True)
    if not ok:
        st.caption(msg)
    if st.button("Retry database connection"):
        _db_status.clear()
        st.rerun()


# ---------------------------------------------------------------- pages
def page_dashboard():
    st.title("📊 Dashboard")
    st.caption("Upload an instrumental recording and let two AI models name the instrument.")
    counts = fe.dataset_counts()
    metrics = ev.load_metrics()
    best = best_file_accuracy(metrics)
    stats = db.get_stats() if db_ok() else None
    c = st.columns(4)
    with c[0]:
        card("Dataset files", sum(counts.values()), f"{len(CLASSES)} instrument classes")
    with c[1]:
        n = sum(models_ready.values())
        card("Trained models", f"{n} / 2", "KNN + RNN")
    with c[2]:
        card("Best test accuracy", f"{best * 100:.1f}%" if best is not None else "-", "file level, held-out files")
    with c[3]:
        card("Classifications", stats["results"] if stats else "-", "stored in MySQL" if stats else "database offline")
    if stats:
        st.caption(
            f"MySQL summary: {stats['agreements']} KNN/RNN agreements | "
            f"{stats['average_confidence'] * 100:.1f}% average final confidence"
        )

    st.subheader("How it works")
    steps = ["Upload audio", "Noise reduction + normalisation", "Segment into 2 s frames",
             "Extract MFCC / Chroma / Spectral", "KNN & RNN predict", "Confidence scores",
             "Compare & show result", "Save history in MySQL"]
    cols = st.columns(4)
    for i, s in enumerate(steps):
        with cols[i % 4]:
            st.markdown(f'<div class="step"><b>{i + 1}.</b> {s}</div>', unsafe_allow_html=True)
            st.write("")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Dataset overview")
        if sum(counts.values()):
            show_fig(viz.plot_class_distribution(counts))
        else:
            st.info("The Dataset folder is empty. Add audio files in **Dataset Manager** (see README).")
    with right:
        st.subheader("Recent classifications")
        if stats:
            rows = db.get_history(8)
            if rows:
                df = pd.DataFrame(rows)[["filename", "final_label", "final_confidence", "uploaded_at"]]
                df["final_confidence"] = (df["final_confidence"] * 100).round(1)
                st.dataframe(df, hide_index=True)
            else:
                st.info("No classifications yet.")
        else:
            st.warning("Connect MySQL to see history (see README).")


def run_prediction(uploaded):
    stored = unique_path(UPLOADS_DIR, f"{int(time.time())}_{safe_name(uploaded.name)}")
    stored.write_bytes(uploaded.getvalue())
    try:
        result = pred.predict_file(stored)
    except (AudioError, pred.ModelNotTrainedError) as exc:
        stored.unlink(missing_ok=True)
        return None, str(exc)
    except Exception as exc:
        stored.unlink(missing_ok=True)
        return None, f"Unexpected error while classifying: {exc.__class__.__name__}: {exc}"
    saved = {"ok": False, "msg": "Database offline - result not saved."}
    if db_ok():
        try:
            uid = db.save_upload(uploaded.name, stored.name, stored.stat().st_size,
                                 result["duration"], result["sr"])
            db.save_classification(uid, result)
            saved = {"ok": True, "msg": "Result saved to MySQL history."}
        except Exception as exc:
            saved = {"ok": False, "msg": f"Could not save to MySQL: {exc}"}
    return {"key": (uploaded.name, uploaded.size), "data": result, "saved": saved}, None


def render_result(res):
    data, final = res["data"], res["data"]["final"]
    agree = data["agreement"]
    agree_html = ("" if agree is None else
                  badge("KNN and RNN agree", "ok") if agree else badge("KNN and RNN disagree", "warn"))
    st.markdown(
        f'<div class="hero"><div class="hero-label">Predicted instrument</div>'
        f'<div class="hero-value">{final["label"]}</div>'
        f'<div class="hero-sub">Confidence {final["confidence"] * 100:.1f}% &nbsp; {agree_html}</div>'
        f'<div class="hero-sub" style="font-size:.8rem">{final["method"]}</div></div>',
        unsafe_allow_html=True)
    cols = st.columns(2)
    for col, key in zip(cols, ("knn", "rnn")):
        with col:
            m = data[key]
            if m is None:
                st.info(f"{key.upper()} model is not trained yet.")
            elif "error" in m:
                st.error(f"{key.upper()} failed: {m['error']}")
            else:
                card(f"{key.upper()} prediction", m["label"], f"confidence {m['confidence'] * 100:.1f}%")
    if res["saved"]["ok"]:
        st.success(res["saved"]["msg"])
    else:
        st.warning(res["saved"]["msg"])

    t1, t2, t3, t4 = st.tabs(["🌊 Waveform", "🎚️ Features", "📊 Probabilities", "🧾 Details"])
    with t1:
        show_fig(viz.plot_waveform(data["raw"], data["processed"], data["sr"]))
        st.caption("Noise reduction applied." if data["noise_reduction_applied"] else
                   "No reliable noise-only part was found, so the signal was only normalised.")
    with t2:
        show_fig(viz.plot_features(data["feature_matrix"], data["sr"]))
        st.markdown("**Average value of every extracted feature**")
        st.dataframe(pd.DataFrame({"feature": data["feature_names"], "mean": data["feature_mean"],
                                   "std": data["feature_std"]}), hide_index=True, height=260)
    with t3:
        probs = {"KNN": data["knn"]["probabilities"] if data["knn"] and "error" not in data["knn"] else None,
                 "RNN": data["rnn"]["probabilities"] if data["rnn"] and "error" not in data["rnn"] else None,
                 "Final": final["probabilities"]}
        show_fig(viz.plot_probabilities(probs))
        table = pd.DataFrame({m: {c: round(p[c] * 100, 2) for c in CLASSES}
                              for m, p in probs.items() if p}).rename_axis("Instrument")
        st.dataframe(table)
    with t4:
        st.write(f"Duration analysed: **{data['duration']:.2f} s**  |  Sample rate: **{data['sr']} Hz**  |  "
                 f"Segments analysed: **{data['n_segments']}**")
        seg = {"start (s)": [round(s, 2) for s in data["segment_starts"]]}
        for key in ("knn", "rnn"):
            m = data[key]
            if m and "error" not in m:
                seg[f"{key.upper()} label"] = m["segment_labels"]
                seg[f"{key.upper()} conf %"] = [round(v * 100, 1) for v in m["segment_confidence"]]
        st.dataframe(pd.DataFrame(seg), hide_index=True)


def page_classify():
    st.title("🎧 Classify Audio")
    if not any(models_ready.values()):
        st.warning("No trained model found yet. Train KNN/RNN first - see **Dataset Manager → Train models** "
                   "or run `python train_knn.py` and `python train_rnn.py`.")
    uploaded = st.file_uploader("Upload an instrumental recording (WAV or MP3)", type=["wav", "mp3"])
    if uploaded is None:
        st.info("Upload a file to begin. Short, clean solo recordings work best.")
        return
    ext = Path(uploaded.name).suffix.lower()
    c = st.columns(3)
    with c[0]:
        card("File", uploaded.name if len(uploaded.name) < 22 else uploaded.name[:19] + "...", ext.upper().strip("."))
    with c[1]:
        card("Size", f"{uploaded.size / 1024:.1f} KB", "uploaded")
    with c[2]:
        card("Type", uploaded.type or "audio", "")
    st.audio(uploaded.getvalue(), format="audio/mpeg" if ext == ".mp3" else "audio/wav")

    if st.button("🔍 Classify Instrument", type="primary"):
        with st.spinner("Cleaning audio, extracting features and running both models..."):
            res, err = run_prediction(uploaded)
        if err:
            st.session_state.pop("result", None)
            st.error(err)
        else:
            st.session_state["result"] = res
    res = st.session_state.get("result")
    if res and res["key"] == (uploaded.name, uploaded.size):
        render_result(res)


def page_evaluation():
    st.title("📈 Model Evaluation")
    st.caption("All numbers are computed on test files that were never used for training.")
    if st.button("🔄 Re-evaluate trained models"):
        try:
            with st.spinner("Evaluating..."):
                ev.evaluate_all()
            st.success("Evaluation updated.")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
    metrics = ev.load_metrics()
    if not metrics:
        st.info("No evaluation results yet. Train at least one model (Dataset Manager → Train models).")
        return
    level_name = st.radio("Evaluation level", ["File level (whole recordings)", "Segment level (2 s segments)"],
                          horizontal=True)
    level = "file" if level_name.startswith("File") else "segment"
    rows, chart = [], {}
    for name, entry in metrics.items():
        m = entry[level]
        rows.append({"Model": name, "Accuracy": m["accuracy"], "Precision": m["precision_weighted"],
                     "Recall": m["recall_weighted"], "F1-score": m["f1_weighted"], "Test samples": m["n_samples"]})
        chart[name] = {"Accuracy": m["accuracy"], "Precision": m["precision_weighted"],
                       "Recall": m["recall_weighted"], "F1-score": m["f1_weighted"]}
    cols = st.columns(max(1, len(rows)))
    for col, r in zip(cols, rows):
        with col:
            card(f"{r['Model']} accuracy", f"{r['Accuracy'] * 100:.1f}%", f"{r['Test samples']} test samples")
    left, right = st.columns([1, 1])
    with left:
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
        st.caption("Precision, recall and F1 are weighted averages over the five instruments.")
    with right:
        show_fig(viz.plot_metric_comparison(chart))
    st.subheader("Confusion matrices")
    normalize = st.checkbox("Normalise rows (show recall per class)")
    cols = st.columns(max(1, len(metrics)))
    for col, (name, entry) in zip(cols, metrics.items()):
        with col:
            show_fig(viz.plot_confusion_matrix(entry[level]["confusion_matrix"], f"{name} - {level} level", normalize))
    st.subheader("Per-instrument report")
    for name, entry in metrics.items():
        with st.expander(f"{name} per-class precision / recall / F1"):
            st.dataframe(pd.DataFrame(entry[level]["per_class"]).T.round(4))
            st.caption(f"Evaluated {entry['evaluated_at']} on {entry['n_test_files']} files / "
                       f"{entry['n_test_segments']} segments.")
    if pred.available_models()["KNN"]:
        info = pred.load_knn()
        st.write(f"**KNN best parameters:** `{info['best_params']}`  |  cross-validation accuracy "
                 f"(training files only): **{info['cv_accuracy'] * 100:.1f}%**")
    if RNN_HISTORY_PATH.exists():
        import json
        st.subheader("RNN training history")
        show_fig(viz.plot_training_history(json.loads(RNN_HISTORY_PATH.read_text())))


def run_training(which, max_files, epochs):
    bar = st.progress(0.0, text="Preparing...")
    status = st.empty()

    def feat_progress(i, total, name):
        bar.progress(min(i / total, 1.0), text=f"Extracting features: {i}/{total} files")

    def epoch_progress(ep, total, logs):
        status.write(f"Epoch {ep}/{total} - loss {logs.get('loss', 0):.4f}, acc {logs.get('accuracy', 0):.3f}, "
                     f"val_acc {logs.get('val_accuracy', 0):.3f}")

    try:
        if which in ("KNN", "Both"):
            import train_knn
            with st.spinner("Training KNN (grid search)..."):
                s = train_knn.train(max_files or None, feat_progress)
            st.success(f"KNN trained - test accuracy (file level): {s['test_accuracy_file_level'] * 100:.1f}%")
            if s["skipped_files"]:
                st.warning(f"{len(s['skipped_files'])} file(s) were skipped, e.g. {s['skipped_files'][0]}")
        if which in ("RNN", "Both"):
            import train_rnn
            with st.spinner("Training RNN - this can take several minutes..."):
                s = train_rnn.train(epochs, 32, max_files or None, feat_progress, epoch_progress)
            st.success(f"RNN trained ({s['epochs_run']} epochs) - test accuracy (file level): "
                       f"{s['test_accuracy_file_level'] * 100:.1f}%")
            if s["skipped_files"]:
                st.warning(f"{len(s['skipped_files'])} file(s) were skipped, e.g. {s['skipped_files'][0]}")
        bar.progress(1.0, text="Done")
        st.info("Open **Model Evaluation** to see the full results.")
    except fe.DatasetError as exc:
        st.error(f"Dataset problem: {exc}")
    except Exception as exc:
        st.error(f"Training failed: {exc.__class__.__name__}: {exc}")


def page_dataset():
    st.title("🗂️ Dataset Manager")
    if "ds_msg" in st.session_state:
        kind, text = st.session_state.pop("ds_msg")
        (st.success if kind == "ok" else st.warning)(text)
    counts = fe.dataset_counts()
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Current dataset")
        st.dataframe(pd.DataFrame({"Instrument": list(counts), "Audio files": list(counts.values())}),
                     hide_index=True)
        st.caption(f"Folder: `{DATASET_DIR}`")
    with right:
        if sum(counts.values()):
            show_fig(viz.plot_class_distribution(counts))

    st.subheader("Add new audio samples")
    st.caption("Files are checked for validity before they are added.")
    instrument = st.selectbox("Instrument", CLASSES)
    st.session_state.setdefault("uploader_key", 0)
    files = st.file_uploader("WAV / MP3 files", type=["wav", "mp3"], accept_multiple_files=True,
                             key=f"ds_up_{st.session_state['uploader_key']}")
    if st.button("➕ Add to dataset", disabled=not files):
        added, failed = 0, []
        for f in files:
            dest = unique_path(DATASET_DIR / instrument, safe_name(f.name))
            dest.write_bytes(f.getvalue())
            try:
                load_audio(dest)
            except AudioError as exc:
                dest.unlink(missing_ok=True)
                failed.append(f"{f.name}: {exc}")
                continue
            added += 1
            if db_ok():
                try:
                    db.add_dataset_record(instrument, dest.name, dest.relative_to(DATASET_DIR).as_posix(),
                                          dest.stat().st_size)
                except Exception:
                    pass
        msg = f"Added {added} file(s) to {instrument}."
        if failed:
            msg += " Rejected: " + " | ".join(failed)
        st.session_state["ds_msg"] = ("ok" if not failed else "warn", msg)
        st.session_state["uploader_key"] += 1
        st.rerun()

    st.subheader("Train models")
    st.caption("Retrain after adding samples. Training uses a fixed file-level train/test split, so test "
               "files are never seen during training.")
    c1, c2 = st.columns(2)
    with c1:
        max_files = st.number_input("Max files per instrument (0 = use all)", 0, 100000, 0, step=50)
    with c2:
        epochs = st.slider("RNN epochs (early stopping enabled)", 5, 200, 60, step=5)
    b1, b2, b3 = st.columns(3)
    which = None
    if b1.button("Train KNN"):
        which = "KNN"
    if b2.button("Train RNN"):
        which = "RNN"
    if b3.button("Train both", type="primary"):
        which = "Both"
    if which:
        run_training(which, int(max_files), int(epochs))


def page_admin():
    st.title("🛡️ Admin Dashboard")
    if not st.session_state.get("admin"):
        pw = st.text_input("Admin password", type="password")
        if st.button("Log in"):
            if pw == ADMIN_PASSWORD:
                st.session_state["admin"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
        st.caption("Default password is set by ADMIN_PASSWORD in your .env file.")
        return
    if st.button("Log out"):
        st.session_state["admin"] = False
        st.rerun()
    if not db_ok():
        st.error(f"MySQL is not connected. {_db_status()[1]}")
        st.info("Check your .env settings and that the MySQL server is running, then press "
                "'Retry database connection' in the sidebar.")
        return

    t1, t2, t3, t4 = st.tabs(["Upload history", "Classification results", "Model performance", "Dataset records"])
    with t1:
        rows = db.get_history(500)
        df = pd.DataFrame(rows)
        if df.empty:
            st.info("No uploads yet.")
        else:
            show = df[["upload_id", "filename", "file_size", "duration", "sample_rate", "uploaded_at"]].copy()
            show["duration"] = show["duration"].round(2)
            st.dataframe(show, hide_index=True)
            c1, c2 = st.columns(2)
            with c1:
                rid = st.number_input("Upload ID to delete", min_value=0, step=1, key="del_up")
                if st.button("Delete this upload record"):
                    db.delete_history_record(rid)
                    st.rerun()
            with c2:
                sure = st.checkbox("I understand this removes ALL history")
                if st.button("Clear entire history", disabled=not sure):
                    db.clear_history()
                    st.rerun()
    with t2:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            search = st.text_input("Search filename or instrument", key="history_search")
        with f2:
            instrument = st.selectbox("Instrument", ["All"] + CLASSES, key="history_instrument")
        with f3:
            start_date = st.date_input("From", value=None, key="history_start")
        with f4:
            end_date = st.date_input("To", value=None, key="history_end")
        rows = db.get_history(
            500,
            search=search,
            instrument=instrument,
            start_date=start_date.isoformat() if start_date else None,
            end_date=end_date.isoformat() if end_date else None,
        )
        df = pd.DataFrame([r for r in rows if r["final_label"]])
        if df.empty:
            st.info("No classification results yet.")
        else:
            for col in ("knn_confidence", "rnn_confidence", "final_confidence"):
                df[col] = (df[col] * 100).round(1)
            cols = ["result_id", "filename", "knn_label", "knn_confidence", "rnn_label", "rnn_confidence",
                    "final_label", "final_confidence", "agreement", "uploaded_at"]
            st.dataframe(df[cols], hide_index=True)
            st.download_button("⬇️ Download CSV", df[cols].to_csv(index=False).encode(),
                               "classification_results.csv", "text/csv")
            st.bar_chart(df["final_label"].value_counts())
    with t3:
        st.markdown("**Latest evaluation (models/metrics.json)**")
        metrics = ev.load_metrics()
        if metrics:
            summary = [{"Model": n, "Level": lv, "Accuracy": e[lv]["accuracy"], "Precision": e[lv]["precision_weighted"],
                        "Recall": e[lv]["recall_weighted"], "F1": e[lv]["f1_weighted"], "Evaluated": e["evaluated_at"]}
                       for n, e in metrics.items() for lv in ("file", "segment")]
            st.dataframe(pd.DataFrame(summary).round(4), hide_index=True)
        else:
            st.info("No evaluation yet.")
        st.markdown("**Evaluation history stored in MySQL**")
        perf = pd.DataFrame(db.get_model_performance())
        if not perf.empty:
            st.dataframe(perf.round(4), hide_index=True)
        else:
            st.info("No rows yet.")
    with t4:
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("🔄 Sync records with Dataset folder"):
                added, removed = db.sync_dataset_records()
                st.success(f"{added} record(s) added, {removed} stale record(s) removed.")
        flt = c2.selectbox("Filter by instrument", ["All"] + CLASSES)
        recs = pd.DataFrame(db.get_dataset_records(flt))
        if recs.empty:
            st.info("No dataset records. Press the sync button to import the files already in Dataset/.")
        else:
            st.dataframe(recs, hide_index=True)
            rid = st.number_input("Record ID to delete", min_value=0, step=1, key="del_rec")
            also_file = st.checkbox("Also delete the audio file from disk")
            if st.button("Delete dataset record"):
                db.delete_dataset_record(rid, also_file)
                st.rerun()
            if also_file:
                st.caption("Retrain the models after deleting audio files.")


{"Dashboard": page_dashboard, "Classify Audio": page_classify, "Model Evaluation": page_evaluation,
 "Dataset Manager": page_dataset, "Admin Dashboard": page_admin}[page]()
