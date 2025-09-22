# streamlit run app\shorts_trend_app.py

# shorts_trend_app.py — Horizons (12/24/36) + Full (48h)
# Modes: Live API (tracking), Test mode (time-compressed)
import os, re, math, time, json, datetime as dt
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ---- dependancies (auto-install if missing) ----
try:
    import shap
except Exception:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap", "--quiet"])
    import shap

try:
    import altair as alt
except Exception:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "altair", "--quiet"])
    import altair as alt

from googleapiclient.discovery import build

# ---------------- Streamlit config ----------------
st.set_page_config(page_title="🔥 YouTube Shorts Trend Predictor", layout="centered")
st.title("🔥 YouTube Shorts Trend Predictor")

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ---------------- Paths (same models as your notebook) ----------------
HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BUNDLES = {
    "h12": {
        "name": "XGB 12h",
        "model":  os.path.join(ROOT, r"models_final\horizon\h12_xgb.model.pkl"),
        "scaler": os.path.join(ROOT, r"models_final\horizon\h12_xgb.scaler.pkl"),
        "meta":   os.path.join(ROOT, r"models_final\horizon\h12_xgb.meta.json"),
    },
    "h24": {
        "name": "XGB 24h",
        "model":  os.path.join(ROOT, r"models_final\horizon\h24_xgb.model.pkl"),
        "scaler": os.path.join(ROOT, r"models_final\horizon\h24_xgb.scaler.pkl"),
        "meta":   os.path.join(ROOT, r"models_final\horizon\h24_xgb.meta.json"),
    },
    "h36": {
        "name": "XGB 36h",
        "model":  os.path.join(ROOT, r"models_final\horizon\h36_xgb.model.pkl"),
        "scaler": os.path.join(ROOT, r"models_final\horizon\h36_xgb.scaler.pkl"),
        "meta":   os.path.join(ROOT, r"models_final\horizon\h36_xgb.meta.json"),
    },
    "full": {
        "name": "XGB Full (48h)",
        "model":  os.path.join(ROOT, r"models_final\model_xgb_isotonic.pkl"),
        "scaler": os.path.join(ROOT, r"models_final\scaler.pkl"),
        "meta":   os.path.join(ROOT, r"models_final\model_card.json"),
        "feature_cols": os.path.join(ROOT, r"models_final\feature_cols.pkl"),
    },
}
SCORABLE_HORIZONS = [12, 24, 36]
DISPLAY_MARKS     = [12, 24, 36, 48]

# ---------------- Session ----------------
ss = st.session_state
ss.setdefault("final_scored", False)
ss.setdefault("anchor_iso", None)
ss.setdefault("video_id", None)
ss.setdefault("tracking", False)
ss.setdefault("last_scored_h", set())
ss.setdefault("last_fetch_ts", 0.0)
ss.setdefault("test_started", False)
ss.setdefault("test_anchor_ts", None)
ss.setdefault("prime_header_done", False)
ss.setdefault("last_snap", None)
# freeze feature rows when a horizon is first reached
ss.setdefault("frozen_features", {})    # keys: "h12","h24","h36","full" -> pd.DataFrame (1 row)
# NEW: logging
ss.setdefault("fetch_log", [])          # list of {Fetched(UTC), Mode, Elapsed_h, Views, Likes, Comments}
ss.setdefault("milestone_log", {})      # keys: "h12","h24","h36","h48" -> {Horizon, Captured(UTC), Views, Likes, Comments}

# ---------------- Utils ----------------
def parse_video_id(s: str) -> str:
    s = (s or "").strip()
    # If it's already an 11-char ID, accept it
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    # Try to extract from typical YouTube URL formats
    m = re.search(
        r"(?:(?:v=|vi=)|/shorts/|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})",
        s
    )
    if not m:
        raise ValueError("Could not extract a YouTube video ID.")
    return m.group(1)


def iso_to_dt(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z","+00:00")).astimezone(dt.timezone.utc)

def hours_between(a_iso: str, b_iso: str) -> float:
    a = iso_to_dt(a_iso); b = iso_to_dt(b_iso)
    return max(0.0, (b - a).total_seconds()/3600.0)

def hours_since(iso_s: str) -> float:
    return hours_between(iso_s, dt.datetime.now(dt.timezone.utc).isoformat())

def parse_iso_duration_to_seconds(iso_s: str) -> int:
    if not iso_s: return 0
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", iso_s)
    if not m: return 0
    h = int(m.group(1) or 0); mm = int(m.group(2) or 0); ss_ = int(m.group(3) or 0)
    return h*3600 + mm*60 + ss_

def safe_div(a,b):
    b = float(b)
    return float(a)/b if b != 0.0 else 0.0

def _is_unavailable_error_msg(msg: str) -> bool:
    m = (msg or "").lower()
    return any(k in m for k in [
        "video not found", "unavailable", "private", "blocked",
        "notfound", "404"
    ])

def preflight_or_none(url: str) -> Optional[Dict]:
    """Validate URL/ID and fetch one snapshot. Return snapshot or None.
    No side-effects here (no start_run/stop_run)."""
    try:
        vid = parse_video_id((url or "").strip())
    except Exception as e:
        st.error(f"Invalid URL or ID: {e}")
        return None

    try:
        snap = fetch_snapshot_live(vid)
        return snap
    except Exception as e:
        msg = str(e)
        if _is_unavailable_error_msg(msg):
            st.warning("The video is not available (deleted/private/blocked).")
        else:
            st.error(f"Fetch failed: {e}")
        return None


# ---------------- YouTube ----------------
def yt_client_and_keys():
    # Collect keys from Streamlit secrets and environment (both single and comma-separated lists)
    keys: List[str] = []
    try:
        s_list = str(st.secrets.get("YOUTUBE_KEYS", "") or "")
        if s_list:
            keys += [k.strip() for k in s_list.split(",") if k.strip()]
        s_one = str(st.secrets.get("YOUTUBE_API_KEY", "") or "").strip()
        if s_one:
            keys.append(s_one)
    except Exception:
        pass
    env_list = os.getenv("YOUTUBE_KEYS", "").strip()
    if env_list:
        keys += [k.strip() for k in env_list.split(",") if k.strip()]
    env_one = os.getenv("YOUTUBE_API_KEY", "").strip()
    if env_one:
        keys.append(env_one)
    # Deduplicate preserving order
    dedup = []
    for k in keys:
        if k and k not in dedup:
            dedup.append(k)
    keys = dedup
    if not keys:
        raise RuntimeError("Missing YOUTUBE_API_KEY or YOUTUBE_KEYS")
    return build("youtube","v3",developerKey=keys[0]), keys, 0

def yt_exec(youtube, keys, idx, builder):
    tries = 0
    while tries < len(keys):
        try:
            return builder(youtube).execute(), youtube, idx
        except Exception as e:
            msg = str(e).lower()
            if "quota" in msg or "403" in msg or "429" in msg:
                idx = (idx + 1) % len(keys)
                youtube = build("youtube","v3",developerKey=keys[idx])
                tries += 1
            else:
                raise
    return builder(youtube).execute(), youtube, idx

def fetch_snapshot_live(video_id: str) -> Dict:
    yt, keys, idx = yt_client_and_keys()
    def videos(ytc): return ytc.videos().list(id=video_id, part="snippet,contentDetails,statistics", maxResults=1)
    vres, yt, idx = yt_exec(yt, keys, idx, videos)
    items = vres.get("items", [])
    if not items: raise ValueError("Video not found / unavailable.")
    v = items[0]; sn = v.get("snippet", {}); stt = v.get("statistics", {}); cd = v.get("contentDetails", {})

    ch_id = sn.get("channelId")
    def chans(ytc): return ytc.channels().list(id=ch_id, part="snippet,statistics", maxResults=1)
    chres, yt, idx = yt_exec(yt, keys, idx, chans)
    ch = chres.get("items", [{}])[0]; csn = ch.get("snippet", {}); cst = ch.get("statistics", {})

    thumbs = sn.get("thumbnails", {}) or {}
    def _best_thumb(t):
        for k in ("maxres", "standard", "high", "medium", "default"):
            u = t.get(k, {}).get("url")
            if u: return u
        return None

    return {
        "video_id": video_id,
        "video_url": f"https://youtu.be/{video_id}",
        "title": sn.get("title",""),
        "description": sn.get("description",""),
        "tags": sn.get("tags", []),
        "categoryId": sn.get("categoryId","0"),
        "publishedAt": sn.get("publishedAt",""),
        "duration": cd.get("duration",""),
        "definition": cd.get("definition",""),
        "caption": cd.get("caption",""),
        "viewCount": int(stt.get("viewCount",0) or 0),
        "likeCount": int(stt.get("likeCount",0) or 0),
        "commentCount": int(stt.get("commentCount",0) or 0),
        "channelId": ch_id,
        "channelTitle": csn.get("title",""),
        "channel_url": f"https://www.youtube.com/channel/{ch_id}" if ch_id else "",
        "channelPublishedAt": csn.get("publishedAt",""),
        "channelViewCount": int(cst.get("viewCount",0) or 0),
        "channelSubscriberCount": int(cst.get("subscriberCount",0) or 0),
        "channelVideoCount": int(cst.get("videoCount",0) or 0),
        "thumbnails": thumbs,
        "thumb_url": _best_thumb(thumbs),
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat()
    }


# ---------------- Features (notebook-aligned) ----------------
def ensure_log_features(df: pd.DataFrame) -> pd.DataFrame:
    add_map = {
        "subscriberCount": "log1p_subscriberCount",
        "channelVideoCount": "log1p_channelVideoCount",
        "channelViewCount": "log1p_channelViewCount",
    }
    for raw, logc in add_map.items():
        if logc not in df.columns and raw in df.columns:
            df[logc] = np.log1p(df[raw].clip(lower=0))
    return df

def extend_velocities(vph: float, lph: float, cph: float) -> Dict[str, float]:
    # Extend to 8 windows for compatibility and smoother averages
    v_m = [1.00, 0.85, 0.70, 0.55, 0.45, 0.35, 0.28, 0.22]
    out = {}
    for i in range(8):
        out[f"view_velocity_t{i+1}"]    = vph * v_m[i]
        out[f"like_velocity_t{i+1}"]    = lph * v_m[i]
        out[f"comment_velocity_t{i+1}"] = cph * v_m[i]
    out.update({
        "avg_view_velocity":   np.mean([out[f"view_velocity_t{i+1}"] for i in range(8)]),
        "avg_like_velocity":   np.mean([out[f"like_velocity_t{i+1}"] for i in range(8)]),
        "avg_comment_velocity":np.mean([out[f"comment_velocity_t{i+1}"] for i in range(8)]),
    })
    return out

def build_features(raw: Dict) -> pd.DataFrame:
    pub_iso = raw.get("publishedAt","")
    elapsed = hours_since(pub_iso) if pub_iso else 0.0
    dur_s = parse_iso_duration_to_seconds(raw.get("duration",""))
    views = float(raw.get("viewCount",0)); likes = float(raw.get("likeCount",0)); comms = float(raw.get("commentCount",0))
    ch_subs = float(raw.get("channelSubscriberCount",0))
    ch_views = float(raw.get("channelViewCount",0))
    ch_vids = float(raw.get("channelVideoCount",0))
    ch_pub = raw.get("channelPublishedAt","")
    ch_age = max(0,(dt.datetime.now(dt.timezone.utc)-iso_to_dt(ch_pub)).days) if ch_pub else 0
    pub_dt = iso_to_dt(pub_iso) if pub_iso else dt.datetime.now(dt.timezone.utc)
    phour = pub_dt.hour; pday = pub_dt.weekday(); pweekend = 1 if pday>=5 else 0
    def_hd = 1 if str(raw.get("definition","")).lower()=="hd" else 0
    cap_on = 1 if str(raw.get("caption","")).lower() in ("true","1","yes") else 0
    cat_id = int(raw.get("categoryId") or 0)
    title_len = len(raw.get("title","") or ""); desc_len = len(raw.get("description","") or ""); tag_count = len(raw.get("tags",[]) or [])
    like_view_ratio = safe_div(likes, max(1.0, views)); comment_view_ratio = safe_div(comms, max(1.0, views))
    denom = max(1.0, elapsed); vph = views/denom; lph = likes/denom; cph = comms/denom
    vdict = extend_velocities(vph, lph, cph)
    base = {
        "elapsed_hours": elapsed,
        "duration_seconds": dur_s,
        "published_hour": phour, "published_dayofweek": pday, "published_weekend": pweekend,
        "channel_age_days": ch_age, "subscriberCount": ch_subs, "channelVideoCount": ch_vids, "channelViewCount": ch_views,
        "views": views, "likes": likes, "comments": comms,
        "views_per_hour": vph, "likes_per_hour": lph, "comments_per_hour": cph,
        "like_view_ratio": like_view_ratio, "comment_view_ratio": comment_view_ratio,
        "categoryId": cat_id, "definition_hd": def_hd, "caption_on": cap_on,
        "title_length": title_len, "desc_length": desc_len, "tag_count": tag_count,
        "log1p_subscriberCount": float(np.log1p(ch_subs)),
        "log1p_channelVideoCount": float(np.log1p(ch_vids)),
        "log1p_channelViewCount": float(np.log1p(ch_views)),
    }
    base.update(vdict)
    df = pd.DataFrame([base])
    df = ensure_log_features(df)
    return df

# ---------------- Notebook-like model helpers ----------------
def load_threshold(meta_path: Optional[str], default_thr=0.50) -> float:
    try:
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            # common keys in your horizon meta
            for k in ["threshold_opt", "Thr", "threshold", "thr"]:
                if isinstance(meta, dict) and k in meta:
                    return float(meta[k])
            if isinstance(meta, list) and len(meta) > 0 and "Thr" in meta[0]:
                return float(meta[0]["Thr"])
            # also accept model_card.json layout
            if isinstance(meta, dict):
                sel = meta.get("selected", {})
                if isinstance(sel, dict) and "threshold" in sel:
                    return float(sel["threshold"])
                ops = meta.get("operating_points", {})
                if isinstance(ops, dict) and "production_default" in ops:
                    return float(ops["production_default"])
    except Exception:
        pass
    return float(default_thr)

def get_expected_features(meta_path: Optional[str], feature_cols_pkl: Optional[str], scaler) -> Optional[List[str]]:
    feats = None
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and "features" in meta:
                feats = list(meta["features"])
        except Exception:
            pass
    if feats is None and feature_cols_pkl and os.path.exists(feature_cols_pkl):
        loaded = joblib.load(feature_cols_pkl)
        if isinstance(loaded, dict) and "feature_cols" in loaded:
            feats = list(loaded["feature_cols"])
        elif isinstance(loaded, (list, tuple, np.ndarray)):
            feats = list(loaded)
    if feats is None and hasattr(scaler, "feature_names_in_"):
        feats = list(scaler.feature_names_in_)
    return feats

def try_extract_tree_model(calibrated_or_raw_model):
    m = calibrated_or_raw_model
    if hasattr(m, "get_booster"):
        return m, "TreeExplainer on raw XGB"
    for attr in ["calibrated_classifiers_", "calibrated_classifiers"]:
        cc_list = getattr(m, attr, None)
        if cc_list:
            for cc in cc_list:
                for leaf_attr in ["estimator", "base_estimator", "classifier"]:
                    inner = getattr(cc, leaf_attr, None)
                    if inner is not None and hasattr(inner, "get_booster"):
                        return inner, "TreeExplainer on underlying XGB (pre-calibration)"
    return None, "KernelExplainer fallback (on calibrated predict_proba)"

def align_and_scale(one_row_df: pd.DataFrame, scaler, expected_cols: List[str]) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    if not expected_cols:
        raise ValueError("Cannot determine expected feature columns for this model.")
    filled = one_row_df.copy()
    for c in expected_cols:
        if c not in filled.columns:
            filled[c] = 0.0
    filled = filled[expected_cols].copy()

    # if scaler has its own names, enforce that exact order
    sc_names = list(getattr(scaler, "feature_names_in_", []))
    if sc_names:
        for c in sc_names:
            if c not in filled.columns:
                filled[c] = 0.0
        filled = filled[sc_names].copy()
        expected_cols = sc_names

    # sanity vs scaler
    n_needed = getattr(scaler, "n_features_in_", len(expected_cols))
    if filled.shape[1] != n_needed:
        raise ValueError(f"Column count mismatch: got {filled.shape[1]}, expected {n_needed}.")

    # Choose input type to avoid sklearn warnings:
    # - If scaler was fit WITH names, pass a DataFrame
    # - If scaler was fit WITHOUT names, pass numpy
    has_names = hasattr(scaler, "feature_names_in_") and len(getattr(scaler, "feature_names_in_", [])) > 0
    X_scaled_np = scaler.transform(filled if has_names else filled.to_numpy(dtype=float))
    X_scaled = pd.DataFrame(X_scaled_np, columns=filled.columns)
    return X_scaled, list(filled.columns), filled

# ---------------- Friendly labels & UI helpers ----------------
FRIENDLY = {
    "avg_view_velocity": "Average View Velocity",
    "avg_like_velocity": "Average Like Velocity",
    "avg_comment_velocity": "Average Comment Velocity",
    "view_velocity_t1": "View Velocity (0–6h)",
    "view_velocity_t2": "View Velocity (6–12h)",
    "view_velocity_t3": "View Velocity (12–18h)",
    "view_velocity_t4": "View Velocity (18–24h)",
    "view_velocity_t5": "View Velocity (24–30h)",
    "view_velocity_t6": "View Velocity (30–36h)",
    "like_velocity_t1": "Like Velocity (0–6h)",
    "like_velocity_t2": "Like Velocity (6–12h)",
    "like_velocity_t3": "Like Velocity (12–18h)",
    "like_velocity_t4": "Like Velocity (18–24h)",
    "comment_velocity_t1": "Comment Velocity (0–6h)",
    "comment_velocity_t2": "Comment Velocity (6–12h)",
    "published_hour": "Published Hour",
    "published_dayofweek": "Day of Week",
    "published_weekend": "Weekend?",
    "channel_age_days": "Channel Age (days)",
    "log1p_subscriberCount": "Channel Subscribers (log)",
    "log1p_channelVideoCount": "Channel Video Count (log)",
    "log1p_channelViewCount": "Channel Views (log)",
    "title_length": "Title Length",
    "desc_length": "Description Length",
    "tag_count": "Tag Count",
    "duration_seconds": "Duration (s)",
    "definition_hd": "HD Video?",
    "caption_on": "Captions On?",
}
def humanize(name: str) -> str:
    return FRIENDLY.get(name, name.replace("_", " ").title())

def reasons_from_shap(top_df: pd.DataFrame, max_items=6) -> List[str]:
    rows = top_df.copy()
    rows["dir"] = rows["SHAP"].apply(lambda v: "↑" if v >= 0 else "↓")
    rows["why"] = rows.apply(lambda r: f"{r['dir']} {humanize(r['Feature'])}", axis=1)
    return rows["why"].head(max_items).tolist()

def bar_chart_from_shap(top_df: pd.DataFrame, title: str):
    df = top_df.copy()
    df["Feature"] = df["Feature"].map(humanize)
    df["Sign"] = np.where(df["SHAP"] >= 0, "Positive", "Negative")

    bar_h = 36
    chart_h = bar_h * len(df) + 12

    chart = alt.Chart(df).mark_bar().encode(
        y=alt.Y(
            "Feature:N",
            sort='-x',
            title="",
            axis=alt.Axis(labelOverlap=False)
        ),
        x=alt.X("SHAP:Q", title="Contribution to Trend Score"),
        # ✅ Explicit color mapping
        color=alt.Color(
            "Sign:N",
            scale=alt.Scale(
                domain=["Positive", "Negative"],
                range=["#2E7D32", "#C62828"]  # green, red
            ),
            legend=alt.Legend(title="Impact")
        ),
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("Value:Q", format=",.3f"),
            alt.Tooltip("SHAP:Q", format=",.3f"),
        ],
    ).properties(width=600, height=chart_h, title=title)

    st.altair_chart(chart, use_container_width=True)


# ---------------- Cached bundle loader ----------------
@st.cache_resource
def load_bundle(key: str, bundle: Dict):
    model = joblib.load(bundle["model"])
    scaler = joblib.load(bundle["scaler"])
    meta_path = bundle.get("meta")
    feat_pkl  = bundle.get("feature_cols")
    thr = load_threshold(meta_path, default_thr=0.50)
    expected_cols = get_expected_features(meta_path, feat_pkl, scaler)
    tree_model, shap_note = try_extract_tree_model(model)
    return {"name": bundle["name"], "model": model, "scaler": scaler, "threshold": thr,
            "expected_cols": expected_cols, "tree_model": tree_model, "shap_note": shap_note}

LOADED = {k: load_bundle(k, v) for k, v in BUNDLES.items()}

# Cache SHAP TreeExplainer per bundle (speed)
@st.cache_resource
def _tree_explainer_for(bundle_key: str):
    b = LOADED[bundle_key]
    if b["tree_model"] is None:
        return None
    return shap.TreeExplainer(b["tree_model"])

# ---------------- Progress helpers ----------------
def draw_progress(elapsed_h: float, anchor_label: str):
    elapsed_h = max(0.0, min(48.0, float(elapsed_h)))
    st.progress(int(elapsed_h / 48.0 * 100), text=f"{elapsed_h:.2f}h elapsed ({anchor_label})")
    marks = " | ".join([("✔ " if elapsed_h >= h else "• ") + f"{h}h" for h in DISPLAY_MARKS])
    st.caption(marks)

def countdown(seconds: int) -> str:
    h = seconds//3600; m = (seconds%3600)//60; s = seconds%60
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------- Logging helpers (NEW) ----------------
def record_fetch(snap: Dict, elapsed_h: float, test: bool):
    entry = {
        "Fetched(UTC)": snap.get("fetched_at",""),
        "Mode": "Test" if test else "Live",
        "Elapsed_h": round(float(elapsed_h), 2),
        "Views": int(snap.get("viewCount", 0)),
        "Likes": int(snap.get("likeCount", 0)),
        "Comments": int(snap.get("commentCount", 0)),
    }
    ss.fetch_log.append(entry)

def record_milestones(elapsed_h: float, snap: Dict):
    for H in [12, 24, 36, 48]:
        key = f"h{H}"
        if elapsed_h >= H and key not in ss.milestone_log:
            ss.milestone_log[key] = {
                "Horizon": H,
                "Captured(UTC)": snap.get("fetched_at",""),
                "Views": int(snap.get("viewCount", 0)),
                "Likes": int(snap.get("likeCount", 0)),
                "Comments": int(snap.get("commentCount", 0)),
            }

def render_logs():
    if ss.milestone_log:
        st.subheader("Milestone captures (12/24/36/48h)")
        df_m = pd.DataFrame(sorted(ss.milestone_log.values(), key=lambda x: x["Horizon"]))
        st.dataframe(df_m, use_container_width=True)
    if ss.fetch_log:
        with st.expander("All API fetches (log)"):
            df_f = pd.DataFrame(ss.fetch_log)
            st.dataframe(df_f, use_container_width=True)

# ---------------- Prediction using frozen features per horizon ----------------
def _model_input_for(model, X_df: pd.DataFrame):
    """Pass DataFrame if model was fit with names; else numpy to avoid warnings."""
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        if all(c in X_df.columns for c in cols):
            return X_df[cols]
        return X_df
    return X_df.values

def predict_with_bundle(one_row_features: pd.DataFrame, bundle_key: str):
    b = LOADED[bundle_key]
    Xs, cols, filled = align_and_scale(one_row_features, b["scaler"], b["expected_cols"])
    Xin = _model_input_for(b["model"], Xs)
    proba = float(b["model"].predict_proba(Xin)[:,1][0])

    # SHAP (tree model pre-calibration) — use cached TreeExplainer when available
    if b["tree_model"] is not None:
        expl = _tree_explainer_for(bundle_key)
        sv = expl.shap_values(Xs.values)
        shap_vals = sv[-1][0] if isinstance(sv, list) else sv[0]
    else:
        f = lambda X: b["model"].predict_proba(X)[:,1]
        bg = np.zeros((50, Xs.shape[1]))
        shap_vals = shap.KernelExplainer(f, bg).shap_values(Xs.values, nsamples=100)[0]

    top_df = (
        pd.DataFrame({"Feature": cols, "Value": filled[cols].iloc[0].values, "SHAP": shap_vals})
          .assign(Abs_SHAP=lambda d: d["SHAP"].abs())
          .sort_values("Abs_SHAP", ascending=False)
          .head(8)[["Feature","Value","SHAP"]]
    )
    return {
        "proba": proba,
        "top_df": top_df,
        "shap_note": LOADED[bundle_key]["shap_note"],
        "threshold": float(b.get("threshold", 0.5)),
    }

def freeze_if_first(hkey: str, features_df: pd.DataFrame):
    if hkey not in ss.frozen_features:
        ss.frozen_features[hkey] = features_df.copy()

def score_now(snap: Dict, elapsed_hours: float, label_prefix: str = ""):
    current_feats = build_features(snap)

    st.subheader("Horizon predictions (12/24/36h)")
    for H in SCORABLE_HORIZONS:  # stacked vertically
        st.markdown(f"### Hour {H}")
        key = f"h{H}"
        if elapsed_hours >= H:
            freeze_if_first(key, current_feats)
            feats = ss.frozen_features[key]
            res = predict_with_bundle(feats, key)

            st.metric(label=f"{label_prefix}{H}h Trending Chance", value=f"{res['proba']*100:.1f}%")
            st.caption(f"Decision @thr={res['threshold']:.3f}: "
                       f"**{'Trending' if res['proba']>=res['threshold'] else 'Not trending'}**")
            st.caption(f"Explanation mode: {res['shap_note']}")

            st.write("Top drivers:")
            for reason in reasons_from_shap(res["top_df"], max_items=6):
                st.write("• " + reason)

            with st.expander("Advanced (feature contributions)"):
                st.dataframe(
                    res["top_df"].assign(Feature=lambda d: d["Feature"].map(humanize)),
                    use_container_width=True
                )
            bar_chart_from_shap(res["top_df"], title=f"{H}h — Feature Influence")

            ss.last_scored_h.add(H)
        else:
            secs_left = max(0, int((H - elapsed_hours)*3600))
            st.caption(f"Pending — {countdown(secs_left)} until Hour {H}")

        st.divider()

    st.subheader("Final (48h)")
    if elapsed_hours >= 48:
        key = "full"
        freeze_if_first(key, current_feats)
        feats = ss.frozen_features[key]
        res = predict_with_bundle(feats, key)

        st.metric(label=f"{label_prefix}48h Trending Chance", value=f"{res['proba']*100:.1f}%")
        st.caption(f"Decision @thr={res['threshold']:.3f}: "
                   f"**{'Trending' if res['proba']>=res['threshold'] else 'Not trending'}**")
        st.caption(f"Explanation mode: {res['shap_note']}")
        st.write("Top drivers:")
        for reason in reasons_from_shap(res["top_df"], max_items=6):
            st.write("• " + reason)

        with st.expander("Advanced (feature contributions)"):
            st.dataframe(res["top_df"].assign(Feature=lambda d: d["Feature"].map(humanize)),
                         use_container_width=True)
        bar_chart_from_shap(res["top_df"], title="48h — Feature Influence")
        ss.final_scored = True
    else:
        secs_left_final = max(0, int((48 - elapsed_hours)*3600))
        st.caption(f"Pending — {countdown(secs_left_final)} until Hour 48")

# =========================
# Modular run helpers
# =========================
def start_run(video_id: str, test: bool = False):
    ss.video_id = video_id
    ss.last_scored_h = set()
    ss.final_scored = False
    ss.prime_header_done = False
    ss.last_snap = None
    ss.frozen_features = {}
    ss.last_fetch_ts = 0.0
    ss.fetch_log = []          # reset logs
    ss.milestone_log = {}      # reset logs
    if test:
        ss.test_started = True
        ss.test_anchor_ts = time.time()
    else:
        ss.tracking = True
        ss.anchor_iso = dt.datetime.now(dt.timezone.utc).isoformat()  # session-now anchor

def stop_run(test: bool = False):
    if test:
        ss.test_started = False
    else:
        ss.tracking = False

def compute_elapsed_hours(test: bool = False) -> float:
    if test:
        secs = max(0.0, (time.time() - (ss.test_anchor_ts or time.time())))
        return secs * (6.0 / 30.0)  # 1min = 12 hours
    return hours_between(ss.anchor_iso, dt.datetime.now(dt.timezone.utc).isoformat())

def need_fetch_now(elapsed_h: float, test: bool = False) -> bool:
    horizon_crossed = any((elapsed_h >= h and h not in ss.last_scored_h) for h in SCORABLE_HORIZONS)
    final_due = (elapsed_h >= 48 and not ss.final_scored)
    tick = False
    if test:
        last_min = int((ss.last_fetch_ts - (ss.test_anchor_ts or time.time())) / 60.0) if ss.last_fetch_ts else -1
        now_min = int(max(0.0, (time.time() - (ss.test_anchor_ts or time.time())) / 60.0))
        tick = (now_min != last_min)
    return horizon_crossed or final_due or tick

def run_once(test: bool = False, label_prefix: str = ""):
    elapsed_h = compute_elapsed_hours(test=test)
    label = "Test (1m = 12h)" if test else "session"
    draw_progress(elapsed_h, label)

    snap = None
    if need_fetch_now(elapsed_h, test=test):
        try:
            snap = fetch_snapshot_live(ss.video_id)
            ss.last_fetch_ts = time.time()
            ss.last_snap = snap
            # NEW: log every API fetch + milestone captures
            record_fetch(snap, elapsed_h, test=test)
            record_milestones(elapsed_h, snap)
            if test and elapsed_h >= 48 and not ss.final_scored:
                st.caption("Fetched final snapshot (test mode).")
        except Exception as e:
            st.error(f"Fetch failed: {e}")

    # first-time lightweight header
    if snap is None and not ss.prime_header_done:
        try:
            snap = fetch_snapshot_live(ss.video_id)
            ss.last_snap = snap
            ss.prime_header_done = True
            # Log the first fetch too
            record_fetch(snap, elapsed_h, test=test)
            record_milestones(elapsed_h, snap)
        except Exception:
            pass

    snap_to_use = snap or ss.last_snap
    if snap_to_use:
        # Create columns for thumbnail and info
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Display the video thumbnail if available
            thumb_url = snap_to_use.get('thumb_url')
            if thumb_url:
                st.image(thumb_url, width=200)
            else:
                st.info("No thumbnail available")
        
        with col2:
            # Display title and channel with larger, bold text
            st.markdown(f"### **Title:** {snap_to_use.get('title','')}")
            st.markdown(f"#### **Channel:** {snap_to_use.get('channelTitle','')}")
            st.markdown(f"**Published:** {snap_to_use.get('publishedAt','')}")
            
            # Add some stats
            views = snap_to_use.get('viewCount', 0)
            likes = snap_to_use.get('likeCount', 0)
            comments = snap_to_use.get('commentCount', 0)
            st.markdown(f"**Views:** {views:,} | **Likes:** {likes:,} | **Comments:** {comments:,}")
        
        # Show logs (milestones + fetches)
        render_logs()
        # Predictions
        score_now(snap_to_use, elapsed_h, label_prefix=label_prefix)
    else:
        st.warning("Waiting for first snapshot…")

    # loop end / finish condition
    if (elapsed_h < 48) or (not ss.final_scored):
        time.sleep(1)
        st.rerun()
    else:
        st.success("Finished — 48h window complete.")
        stop_run(test=test)

# ---------------- Mode selector (2 modes only) ----------------

mode = st.radio("Mode", ["Live API (tracking)", "Test mode (time-compressed)"], horizontal=True)

# -------- Live API (tracking) --------
if mode == "Live API (tracking)":
    url = st.text_input("YouTube Shorts URL or ID")
    colA, colB = st.columns([1,1])
    
    # Initialize confirmation state
    if 'show_confirm_stop' not in ss:
        ss.show_confirm_stop = False
        
    with colA:
        if st.button("Start tracking", type="primary") and not ss.tracking:
            snap = preflight_or_none(url)
            if snap:  # only start if we got a valid snapshot
                start_run(snap["video_id"], test=False)
                ss.last_snap = snap
                ss.prime_header_done = True
                ss.show_confirm_stop = False  # Reset confirmation state
                st.success("Tracking started")
                st.rerun()

    with colB:
        # Show Reset button if tracking is complete, otherwise show Stop button
        if ss.final_scored:
            if st.button("Reset", type="secondary"):
                # Reset all tracking state
                ss.tracking = False
                ss.final_scored = False
                ss.video_id = None
                ss.anchor_iso = None
                ss.last_scored_h = set()
                ss.frozen_features = {}
                ss.fetch_log = []
                ss.milestone_log = {}
                ss.show_confirm_stop = False
                st.info("Tracking reset. You can now enter a new URL.")
                st.rerun()
        elif ss.tracking:
            if not ss.show_confirm_stop:
                # Calculate time remaining
                elapsed_h = compute_elapsed_hours(test=False)
                time_remaining = max(0, 48 - elapsed_h)
                hours = int(time_remaining)
                minutes = int((time_remaining - hours) * 60)
                
                time_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"
                
                if st.button("Stop tracking", type="secondary"):
                    ss.show_confirm_stop = True
                    st.rerun()
            else:
                # Show confirmation dialog
                elapsed_h = compute_elapsed_hours(test=False)
                time_remaining = max(0, 48 - elapsed_h)
                hours = int(time_remaining)
                minutes = int((time_remaining - hours) * 60)
                time_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"
                
                st.warning(f"Are you sure? There's still {time_str} remaining in the tracking period.")
                
                confirm_col1, confirm_col2 = st.columns(2)
                with confirm_col1:
                    if st.button("Yes, stop tracking", type="primary"):
                        stop_run(test=False)
                        ss.show_confirm_stop = False
                        st.info("Tracking stopped.")
                        st.rerun()
                with confirm_col2:
                    if st.button("Cancel", type="secondary"):
                        ss.show_confirm_stop = False
                        st.rerun()

    if ss.tracking and ss.video_id and ss.anchor_iso and not ss.show_confirm_stop:
        run_once(test=False, label_prefix="")

# -------- Test mode (sped up: 30 sec = 6h) --------
elif mode == "Test mode (time-compressed)":
    url = st.text_input("YouTube/Shorts URL or ID (fetched every 30 seconds)")
    st.caption("In test mode, **30 seconds = 6 hours**. Hour 12 after 1 minute, Hour 24 after 2 minutes, etc.")
    
    # Initialize confirmation state
    if 'show_confirm_stop_test' not in ss:
        ss.show_confirm_stop_test = False
        
    col1, col2 = st.columns([1, 1])

    with col1:
        if not ss.test_started and st.button("Start test", type="primary"):
            snap = preflight_or_none(url)
            if snap:
                start_run(snap["video_id"], test=True)
                ss.last_snap = snap
                ss.prime_header_done = True
                ss.show_confirm_stop_test = False  # Reset confirmation state
                st.success("Tracking Test started.")
                st.rerun()

    with col2:
        # Show Reset button if test is complete, otherwise show Stop button
        if ss.final_scored:
            if st.button("Reset", type="secondary"):
                # Reset all test state
                ss.test_started = False
                ss.final_scored = False
                ss.video_id = None
                ss.test_anchor_ts = None
                ss.last_scored_h = set()
                ss.frozen_features = {}
                ss.fetch_log = []
                ss.milestone_log = {}
                ss.show_confirm_stop_test = False
                st.info("Test reset. You can now enter a new URL.")
                st.rerun()
        elif ss.test_started:
            if not ss.show_confirm_stop_test:
                if st.button("Stop test", type="secondary"):
                    ss.show_confirm_stop_test = True
                    st.rerun()
            else:
                # Show confirmation dialog
                elapsed_h = compute_elapsed_hours(test=True)
                time_remaining = max(0, 48 - elapsed_h)
                
                # Convert to real minutes (since 30 sec = 6 hours in test mode)
                real_seconds_remaining = time_remaining / (6.0 / 30.0)
                minutes = int(real_seconds_remaining / 60)
                seconds = int(real_seconds_remaining % 60)
                
                time_str = f"{minutes}m {seconds}s"
                
                st.warning(f"Are you sure? There's still {time_str} remaining in the test.")
                
                confirm_col1, confirm_col2 = st.columns(2)
                with confirm_col1:
                    if st.button("Yes, stop test", type="primary"):
                        stop_run(test=True)
                        ss.show_confirm_stop_test = False
                        st.info("Test stopped.")
                        st.rerun()
                with confirm_col2:
                    if st.button("Cancel", type="secondary"):
                        ss.show_confirm_stop_test = False
                        st.rerun()

    if ss.test_started and ss.video_id and not ss.show_confirm_stop_test:
        try:
            run_once(test=True, label_prefix="[Test] ")
        except Exception as e:
            if _is_unavailable_error_msg(str(e)):
                st.warning("The video became unavailable during tracking. Stopping.")
                stop_run(test=True)
                st.stop()
            else:
                st.error(f"Fetch failed: {e}")