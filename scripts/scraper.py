import os
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# === User: specify the batch folder name here ===
FOLDER_NAME = "batch_20250922"  # <-- Example change this for each run
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
batch_folder = os.path.join(ROOT_DIR, "data", "snapshots", FOLDER_NAME)

now = datetime.utcnow()
timestamp = now.strftime("%Y%m%d_%H%M%S")
track_time = now.isoformat("T") + "Z"

# Load API keys
load_dotenv()
api_keys = os.getenv("YOUTUBE_KEYS", "").split(",")
if not api_keys or not api_keys[0]:
    raise ValueError("❌ No API keys found in YOUTUBE_KEYS")

key_index = 0
api_usage_count = [0 for _ in api_keys]

def build_youtube_client(key):
    print(f"🔑 Using API key {key[:10]}...")
    return build("youtube", "v3", developerKey=key)

youtube = build_youtube_client(api_keys[key_index])

def safe_execute(request_func):
    global key_index, youtube, api_usage_count
    for _ in range(len(api_keys)):
        try:
            api_usage_count[key_index] += 1
            return request_func().execute()
        except HttpError as e:
            if e.resp.status == 403:
                print(f"[!] Quota exhausted for key {api_keys[key_index][:10]}... switching")
                key_index = (key_index + 1) % len(api_keys)
                youtube = build_youtube_client(api_keys[key_index])
                continue
            raise e
    raise Exception("❌ All API keys exhausted.")

# Automatically find the discovered_metadata_*.csv file
discovered_files = [f for f in os.listdir(batch_folder) if f.startswith("discovered_metadata_") and f.endswith(".csv")]
if not discovered_files:
    raise FileNotFoundError(f"❌ No discovered_metadata_*.csv found in {batch_folder}")
discovered_path = os.path.join(batch_folder, discovered_files[0])
print(f"📥 Using discovered file: {discovered_path}")

# Load discovered video metadata
df_videos = pd.read_csv(discovered_path)
video_ids = df_videos["video_id"].dropna().unique()

results = []

def fetch_snapshot(video_id):
    try:
        res = safe_execute(lambda: youtube.videos().list(
            part="statistics,snippet",
            id=video_id
        ))
        items = res.get("items", [])
        if not items:
            print(f"[!] Video {video_id} not found or inaccessible.")
            return None

        item = items[0]
        stats = item.get("statistics", {})
        snippet = item.get("snippet", {})

        return {
            "track_timestamp": track_time,
            "video_id": video_id,
            "title": snippet.get("title", ""),
            "viewCount": int(stats.get("viewCount", 0)),
            "likeCount": int(stats.get("likeCount", 0)),
            "commentCount": int(stats.get("commentCount", 0))
        }
    except Exception as e:
        print(f"[!] Error fetching {video_id}: {e}")
        return None

# Fetch stats
for vid in video_ids:
    snap = fetch_snapshot(vid)
    if snap:
        results.append(snap)

# Save snapshot
snapshot_df = pd.DataFrame(results)
snapshot_path = os.path.join(batch_folder, f"snapshot_{timestamp}.csv")
snapshot_df.to_csv(snapshot_path, index=False)
print(f"✅ Saved snapshot for {len(snapshot_df)} videos → {snapshot_path}")

# API Key Usage Summary 
print("\n📊 API Key Usage Summary:")
for i, key in enumerate(api_keys):
    print(f"  🔑 Key {i+1} ({key[:10]}...): {api_usage_count[i]} calls")
