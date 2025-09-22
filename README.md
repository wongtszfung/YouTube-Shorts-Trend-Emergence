# YouTube Shorts Trend Prediction

This is Final Year Project predicting whether a YouTube Shorts video will trend within 48 hours using early engagement metrics and video metadata.

Built for marketers and analysts, the system includes:
- Data collection from YouTube API
- Temporal engagement snapshotting
- Multi-horizon classification (12h, 24h, 36h, 48h)
- Explainability with SHAP
- Streamlit app for real-time prediction

---

## 🗂 Project Structure

```
data/
├── snapshots/
│   └── batch_YYYYMMDD/
│       ├── discovered_metadata_YYYYMMDD.csv # Initial 
│       └── snapshot_YYYYMMDD_HHMMSS.csv     # Periodic

scripts/
├── discover_ids.py      # Collect fresh videos from YouTube
├── run_scraper.py       # Fetch snapshot stats for videos
├── scraper.py           # Snapshot helper functions

notebooks/
├── Merge_snapshots.ipynb   # Prepare labeled dataset
├── Model_Dev.ipynb         # Train/evaluate ML models

app/
└── shorts_trend_app.py  # Streamlit app interface

models_final/
└── ...                  # Saved models and config (e.g. XGB, LR, scalers, SHAP metadata)
```

---

## Setup Instructions

### 1. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## API Key Setup

Create a `.env` file in the root folder:

```
# .env
YOUTUBE_KEYS=your_key1,your_key2,your_key3
```

> Add multiple keys (comma-separated) to avoid quota limits.

### How to Get YouTube Data API Keys

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project
3. Navigate to **APIs & Services** → **Library**
4. Search for **YouTube Data API v3** and click **Enable**
5. Go to **Credentials** → **Create Credentials** → **API key**
6. Copy the key and paste it into your `.env` file
7. Repeat to generate multiple keys if needed

> Add multiple keys (comma-separated) to avoid quota limits.

## 🚀 Launching the App (Main Entry Point)

Run the Streamlit app for live predictions and SHAP-based explainability:

```bash
streamlit run app/shorts_trend_app.py
````

### Features

* Paste a YouTube Shorts link for analysis
* Predict whether the video will trend at 12h, 24h, 36h, and 48h
* View SHAP visualizations and full prediction audit logs

---

### 🎯 How to Use the Interface

1. **Paste** a YouTube Shorts link (e.g., `https://www.youtube.com/shorts/abc123`)
2. **Click "Predict"** to begin analysis
3. The app will:

   * Extract the video ID
   * Fetch current metadata and engagement stats
   * Run predictions at all decision horizons (12, 24, 36hr)
   * Display trend decision, probabilities, and SHAP explanations

---

### What You'll See

* ✅ A **decision card** with calibrated trend probabilities
* 📊 **SHAP plots** showing feature contributions
* 📋 A **log panel** with full video metadata and model rationale

> No retraining required. You can launch and use the app immediately after setup.

---

## Adding More Data

To grow your dataset:

1. Re-run `discover_ids.py` for fresh videos  
2. Run`run_scraper.py`  
3. Merge snapshots and re-label in `Merge_snapshots.ipynb`  
4. Retrain models using `model_dev.ipynb`  
5. Restart Streamlit app to use updated models

---

## Step 1: Discover New Videos

Run the script to discover recent YouTube Shorts:

```bash
python scripts/discover_ids.py
```

This:
- Runs topical queries
- Filters recent Shorts
- Saves a batch folder like:  
  `data/snapshots/batch_20250922/discovered_metadata_20250922.csv`

## Step 2: Take Snapshots Over Time

To track engagement (views, likes, comments):

### 1. Edit the folder name:
Inside `scripts/scraper.py`:
```python
FOLDER_NAME = "batch_20250922"
```

### 2. Run snapshot collection:
```bash
python scripts/run_scraper.py
```

This:
- Loads the discovered metadata
- Fetches current engagement stats
- Appends a timestamped snapshot CSV to the same folder

Repeat this every few hours for better training signal.

## Step 3: Label & Merge Snapshots

Open:

```
notebooks/Merge_snapshots.ipynb
```

Run the notebook to:
- Merge discovered metadata with snapshots
- Compute temporal velocity features
- Label videos as trending or not based on rules
- Output a final dataset to:  
  `data/processed/video_features.csv`
  `data/model_ready/model_ready.csv`


## Step 4: Train the Prediction Model

Open:

```
notebooks/model_dev.ipynb
```

Then:

 **Run All Cells** to:

- Load the labeled dataset
- Train baseline models (Logistic Regression, Decision Tree, XGBoost)
- Tune XGBoost (optional)
- Calibrate output probabilities
- Evaluate across 12h, 24h, 36h, 48h
- Save model artifacts into `models_final/`

Artifacts include:
- `.pkl` files for models and scalers
- `.json` files with metadata
- A full model card

---
