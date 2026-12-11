# AI-Based Instrumental Music Classification System (KNN + RNN)

A Flask web application that identifies **Piano, Guitar, Violin, Flute and Drums** from an
uploaded WAV/MP3 file, using a **KNN** model (scikit-learn) and an **RNN / Bi-LSTM** model
(TensorFlow-Keras), with results and history stored in **MySQL**.

> No data or accuracy numbers are fabricated. You must add real labelled audio to `Dataset/`,
> train the models, and every score shown is measured on held-out test files.

---------------------------------------------------------------------------

## 1. Folder structure

```
AI_Music_Classification/
├── Dataset/                 <- put labelled audio here
│   ├── Piano/  Guitar/  Violin/  Flute/  Drums/
├── models/                  <- trained models, feature cache, metrics (auto-created)
├── uploads/                 <- files uploaded through the web app
├── templates/               <- Flask Jinja2 HTML templates (dark obsidian-teal UI)
├── src/
│   ├── config.py            <- all paths and settings
│   ├── data_utils.py        <- leak-free train/test split (by file)
│   └── visualization.py     <- Matplotlib / Seaborn charts
├── app.py                   <- Flask dashboard & API (run this)
├── preprocessing.py         <- loading, noise reduction, normalisation, segmentation
├── feature_extraction.py    <- MFCC, Chroma, Centroid, Bandwidth, ZCR + dataset builder
├── train_knn.py             <- trains and saves the KNN model
├── train_rnn.py             <- trains and saves the RNN model
├── prediction.py            <- loads models and classifies a file
├── evaluation.py            <- accuracy, precision, recall, F1, confusion matrices
├── database.py              <- MySQL layer (PyMySQL)
├── import_dataset.py        <- helper to copy a downloaded dataset into Dataset/
├── requirements.txt   .env.example
```

## 2. Installation

Use **Python 3.10 or 3.11** (best TensorFlow compatibility).

```bash
cd AI_Music_Classification
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

MP3 files are decoded by `soundfile`/`librosa`. If an MP3 fails to load, install **ffmpeg**
(Windows: `winget install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`, macOS: `brew install ffmpeg`).

## 3. MySQL setup

1. Install MySQL Server (or XAMPP/MariaDB) and make sure it is running.
2. Copy `.env.example` to `.env` and fill in your values:
   ```
   MYSQL_HOST=localhost
   MYSQL_PORT=3306
   MYSQL_USER=root
   MYSQL_PASSWORD=your_mysql_password
   MYSQL_DATABASE=ai_music_classification
   ADMIN_PASSWORD=admin123
   ```
3. That is all - the database and four tables (`uploads`, `classification_results`,
   `model_performance`, `dataset_records`) are created automatically on first start.
   The sidebar shows **MySQL: connected / offline**. If MySQL is offline the app still
   classifies audio but cannot save history.

## 4. Dataset: download and organise

Every class folder needs real recordings. **Minimum to run: ~10 files per instrument;
recommended: 100+ per instrument, balanced.** Train/test are split by *file* (80/20).

No single public dataset contains all five instruments, so combine sources:

| Instrument | Suggested source |
|---|---|
| Piano, Guitar, Violin, Flute | **IRMAS** training set (Zenodo - search "IRMAS dataset"): folders `pia`, `gac`, `vio`, `flu` |
| Drums | A drum-sample / drum-loop dataset from Kaggle or Freesound, or your own recordings |
| Any | Your own recordings, royalty-free clips, other open datasets |

**Importing IRMAS** (after downloading and unzipping):
```bash
python import_dataset.py --source "D:/IRMAS-TrainingData" --layout irmas --max-per-class 300
```
**Importing any folder that already has sub-folders named Piano/Guitar/...:**
```bash
python import_dataset.py --source "D:/my_audio" --layout folders
```

## 5. Train the models

Command line:
```bash
python train_knn.py
python train_rnn.py --epochs 60
python evaluation.py          # optional: re-evaluates both models
```
Or click **Dataset Manager -> Train models** inside the web app.

## 6. Run the application

```bash
python app.py
```
Open http://localhost:5000 . Pages: **Dashboard, Classify Audio, Model Evaluation,
Dataset Manager, Admin Dashboard** (password = `ADMIN_PASSWORD`).

## 7. How it works

1. **Upload** WAV/MP3 -> information + audio player.
2. **Preprocessing**: mono, 22.05 kHz, spectral-gating noise reduction, peak normalisation, silence trimming.
3. **Segmentation**: 2-second frames with 1-second hop; silent segments are discarded.
4. **Features** per frame (35 values): 20 MFCC, 12 Chroma, Spectral Centroid, Spectral Bandwidth, Zero Crossing Rate.
5. **KNN** receives the mean + standard deviation of each feature (70 values, standardised; `k`, weights and distance metric are tuned with file-grouped cross-validation).
6. **RNN** (Bidirectional LSTM -> LSTM -> Dense) receives the full frame-by-frame sequence (T x 35).
7. Segment probabilities are averaged per file -> **confidence** and class probabilities for each model; the **final prediction** is the average of both models.
8. Results, charts and history (MySQL) are shown/saved.
