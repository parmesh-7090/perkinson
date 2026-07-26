# VoicePD Detector – Flask Web App for Voice-Based Parkinson's Screening

VoicePD Detector is an end‑to‑end Flask application that turns short voice recordings into an explainable Parkinson’s Disease risk screening. It bundles audio conversion, feature extraction, an ensemble of production‑ready ML models, and an interactive dashboard for exploratory data analysis—all in a single deployable project.

> **Disclaimer**  
> This project is a proof of concept. It is **not** a medical device and must not be used as a substitute for professional diagnosis or treatment. Always consult qualified healthcare providers for medical advice.

---

## Table of Contents

- [Highlights](#highlights)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Configuration & Assets](#configuration--assets)
- [How Predictions Work](#how-predictions-work)
- [REST API Reference](#rest-api-reference)
- [User Interface](#user-interface)
- [Data & Models](#data--models)
- [Logging & Troubleshooting](#logging--troubleshooting)
- [Extending the Project](#extending-the-project)
- [Limitations & Next Steps](#limitations--next-steps)

---

## Highlights

- **Bundled audio toolchain** – ships with Windows `ffmpeg` binaries and auto-configures PATH for seamless audio conversion.
- **Feature-rich extraction** – `AudioFeatureExtractor` composes >50 acoustic, spectral, and statistical speech metrics (MFCCs, jitter/shimmer, harmonicity, TQWT, DFA, RPDE, etc.).
- **Ensemble inference** – `ModelManager` combines LightGBM, Random Forest, and SVM outputs with calibrated probabilities and agreement reporting.
- **Interactive web UI** – Tailwind CSS + vanilla JS frontend supports recording, uploads, sample playback, dark mode, and multi-language text labels (English, Spanish, Hindi + live translation).
- **Built-in EDA console** – `/eda` route reproduces notebook-style analysis (describe tables, correlation heatmaps, class distributions, model training simulations) directly in the browser.
- **Robust error handling** – dedicated exception classes (`errors.py`), rotating file logs, graceful user feedback, and temporary file cleanup.

---

## Project Structure

```
flask-app/
├── app.py                 # Flask entrypoint and route definitions
├── config.py              # Centralized paths & feature list configuration
├── errors.py              # Custom exception hierarchy used across the app
├── utils.py               # Logging, ffmpeg setup, audio conversion helpers
├── features.py            # Core audio feature extraction pipeline
├── models.py              # Ensemble model loading and inference logic
├── eda_utils.py           # Plotly-based EDA & training simulation helpers
├── templates/             # Tailwind-powered HTML templates (index, EDA, about, error pages)
├── static/                # Audio samples, images, generated analysis assets
├── data/                  # Training dataset (`main_traning_data.csv`)
├── models/                # Serialized ML artefacts (.pkl/.txt)
├── logs/                  # Rotating app logs (written at runtime)
├── bin/                   # Bundled ffmpeg/ffprobe executables (Windows)
└── requirements.txt       # Python dependencies
```

---

## Prerequisites

- **Python** 3.10 or later (3.11 recommended for Apple Silicon / Linux builds).
- **FFmpeg**
  - Windows: already bundled in `bin/`. Do not delete these files.
  - macOS/Linux: install via package manager (`brew install ffmpeg`, `sudo apt install ffmpeg`) or place the binaries in `bin/`.
- Optional but recommended: a Python virtual environment (`python -m venv .venv`).

---

## Quick Start

1. **Clone or copy the project**
   ```bash
   git clone https://github.com/Darshanroy/Perkinson-detection.git
   cd Perkinson-detection
   ```

2. **Create & activate a virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```

3. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run the Flask server**
   ```bash
   python app.py
   ```
   The app listens on `http://0.0.0.0:5000` (use `http://localhost:5000` locally).

5. **Use the UI**
   - Home page: record/upload audio, try samples, view real-time risk gauge.
   - EDA page: explore dataset metrics and simulate retraining.
   - About page: read methodology, privacy stance, and disclaimer.

> **Tip:** If you relocate the project, ensure the `bin/`, `models/`, `static/audio/`, and `data/` folders move with it—paths are resolved relative to the repository root.

### FFmpeg Setup (Windows, macOS, Linux)

`AppUtils.configure_ffmpeg_path()` attempts to locate FFmpeg in two ways:

1. **System installation** – If `ffmpeg` and `ffprobe` are already available on your `PATH` (common on Linux/macOS), the app will use them automatically—no extra steps required.
2. **Bundled binaries** – If FFmpeg is not on the `PATH`, the app looks for executables inside `bin/` and prepends that directory to `PATH` at runtime.

Platform-specific guidance:

- **Windows**: The repo ships with prebuilt `ffmpeg.exe` / `ffprobe.exe` in `bin/`. Leave them in place or replace with a newer build if required.
- **macOS**:
  ```bash
  brew install ffmpeg
  ```
  After installation, run `ffmpeg -version` to verify it’s on your `PATH`. Alternatively, download static binaries from [ffmpeg.org](https://ffmpeg.org/download.html), place them inside `bin/`, and strip the `.exe` extension.
- **Linux**:
  ```bash
  sudo apt update && sudo apt install ffmpeg    # Debian/Ubuntu
  sudo dnf install ffmpeg                       # Fedora/RHEL
  ```
  Custom builds can also be dropped into `bin/` (ensure they are executable via `chmod +x`).

If both detection strategies fail, the app raises a `ConfigurationError` with instructions—double-check that FFmpeg is installed and accessible.

#### Minimal Linux setup for Render deployments

Render’s build environment mounts system directories as read-only, so `apt-get` cannot be used. The repository includes a `render.yaml` blueprint that downloads a static FFmpeg/ffprobe bundle during the build stage and copies it into `bin/`:

```yaml
buildCommand: |
  pip install --upgrade pip
  pip install -r requirements.txt
  mkdir -p bin
  curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o /tmp/ffmpeg.tar.xz
  mkdir -p /tmp/ffmpeg
  tar -xf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1
  cp /tmp/ffmpeg/ffmpeg ./bin/ffmpeg
  cp /tmp/ffmpeg/ffprobe ./bin/ffprobe
  chmod +x ./bin/ffmpeg ./bin/ffprobe
```

When deploying to other Linux hosts where `apt`/`yum` is available, you can replace this block with your preferred package-manager command or reuse an existing FFmpeg installation.

---

## Configuration & Assets

- `AppConfig` in `config.py` centralizes absolute paths for static files, data, logs, and model artefacts. Directories are auto-created at import time.
- `AppUtils.configure_ffmpeg_path()` is invoked during startup and again within `app.py`. Remove or adjust this ONLY if you manage FFmpeg via system PATH.
- Update constants or extend `FEATURE_COLS` in `config.py` when retraining models with new features—this drives the dataframe schema used in prediction.

---

## How Predictions Work

1. **Upload/record** – Frontend gathers audio via browser microphone, local file, or bundled samples; optional gender metadata is included to guide feature engineering.
2. **Conversion** – `AppUtils.convert_to_wav()` standardizes audio to 16 kHz mono WAV using `pydub` (FFmpeg-backed).
3. **Feature extraction** – `AudioFeatureExtractor.extract_all_features()` performs:
   - Pre-processing: trimming, normalization, even-length padding.
   - Time/frequency features (Librosa YIN pitch, RMS, MFCC + deltas).
   - Biomechanical voice metrics (Praat jitter/shimmer, formants, harmonicity).
   - Complexity metrics (RPDE, DFA, TQWT energies & entropy).
4. **Inference** – `ModelManager.ensemble_predict()` loads serialized LightGBM, Random Forest, and SVM models along with the SVM scaler, produces per-model probabilities, derives a majority vote, and reports:
   - `prediction_label` – human-readable outcome.
   - `risk_score` – averaged probability scaled to 0–100%.
   - `details` – model agreement count, basis description, aggregated confidence.
5. **Response** – Flask returns JSON consumed by the frontend to update the gauge and textual insights.

All temporary files are cleaned up even when errors occur. Custom exceptions (`AudioProcessingError`, `FeatureExtractionError`, etc.) surface clear messages back to the UI.

---

## REST API Reference

- `POST /predict`
  - **Form Data**
    - `audio`: binary audio payload (any FFmpeg-readable format; converted to WAV internally).
    - `gender`: `male` or `female` (defaults to `male` if omitted).
  - **Responses**
    - `200 OK` – JSON with `prediction_label`, `risk_score`, `details`, `status_code`.
    - `4xx/5xx` – JSON error message when files are missing, features cannot be extracted, or models failed to load.
- `GET /audio/<filename>` – Serves static audio files from `static/audio/`.
- UI pages (`/`, `/eda`, `/about`) render via Jinja templates and fetch additional data through `GET /eda_data`.

---

## User Interface

- **Home (`/`)**
  - Three analysis modes: record, upload, or sample playback.
  - Animated analysis progress (facts carousel), real-time gauge, and detailed result breakdown.
  - Theme toggle (light/dark) persisted in `localStorage`.
  - Language selector with pre-translated English/Spanish/Hindi and on-demand simulated translations for additional locales.
- **EDA (`/eda`)**
  - Dataset summary (shape, feature list, info dump).
  - Plotly visuals: describe table, class & gender distributions, correlation heatmap, top feature boxplots.
  - Interactive controls for univariate/bivariate plots and a “training simulation” that retrains LightGBM / Random Forest / SVM with custom hyperparameters, returning updated metrics and plots.
- **About (`/about`)**
  - Mission statement, technology overview, data privacy policy, and reusable medical disclaimer banner.
  - Creator profile card with contact links.
- **Error pages**
  - Custom `404.html` and `500.html` templates styled consistently with the main layout.

Static assets (images, generated PNGs, CSV results) live in `static/`, while rotating logs are written to `logs/app.log`.

---

## Data & Models

- **Dataset** – `data/main_traning_data.csv` contains the engineered feature matrix backed by the EDA utilities. Columns align with `AppConfig.FEATURE_COLS` plus metadata (`id`, `class`, `gender`, `is_duplicate`).
- **Model artefacts**
  - `models/lightgbm_model.pkl`
  - `models/random_forest_model.pkl`
  - `models/svm_model.pkl`
  - `models/svm_scaler.pkl`
  - `models/lightgbm_model.txt` (LightGBM booster dump for interpretability).

When retraining, regenerate these artefacts and keep pickle versions compatible with your runtime Python & scikit-learn versions.

Screenshots and supporting visuals can be found in `static/images/`, e.g.:

```
static/images/training_summary_table.png
static/images/confusion_matrix_example.png
static/images/img.jpg  # Creator profile picture
```

---

## Logging & Troubleshooting

- Logging is configured via `AppUtils.setup_logging()` to write to `logs/app.log` with rotation (1 MB × 10 backups) and mirror to stdout.
- Common issues:
  - **“Models not loaded”** – ensure `.pkl` files exist, are readable, and match the Python version used to serialize them.
  - **Audio conversion failures** – verify FFmpeg availability; on non-Windows systems the bundled binaries may not run.
  - **Feature extraction errors** – extremely short or silent recordings trigger `FeatureExtractionError`. Ensure input audio contains ≥0.3 seconds of voiced audio.
  - **EDA data missing** – check that `data/main_traning_data.csv` exists; otherwise, `eda_utils.py` will surface a clear error block in the UI.

---

## Extending the Project

- **Add new audio samples** – drop files into `static/audio/`; they are auto-listed on the home page.
- **Customize feature pipeline** – extend `AudioFeatureExtractor` methods and update `AppConfig.FEATURE_COLS` accordingly; re-train and export updated models.
- **Integrate new models** – modify `ModelManager` to load additional estimators or alternative voting/stacking strategies.
- **Deploy to production**
  - Use a WSGI-compatible server (Gunicorn/Waitress) or Docker for scaling.
  - Move environment-specific secrets or settings into environment variables and consume them in `config.py`.
- **Notebook-to-app parity** – `eda_utils.py` mirrors the original experimentation notebook; adapt it to surface any custom analyses you rely on.

---

## Limitations & Next Steps

- Not approved for clinical use; predictions should only inform, never diagnose.
- Voice-only signals can miss non-vocal Parkinson’s signatures; consider multimodal data for higher fidelity.
- Bundled FFmpeg executables target Windows; install platform-appropriate binaries (e.g., via package manager) or place them in `bin/` for Linux/macOS deployments.
- Live translation is simulated; for production, wire it to a proper translation API with caching and rate limiting.
- No automated tests are included—add unit tests for feature extraction and model inference before shipping to production.




