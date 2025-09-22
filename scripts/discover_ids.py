import os
import json
import random
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Load Multiple API Keys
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

# Product-focused discovery queries
#ALTER THIS TO CHANGE CONTENT RETRIEVED
SEARCH_QUERIES = [
    # Beauty
    "cerave routine","cosrx review","kbeauty haul","retinol beginner","skin tint review",
    "dupe vs original","sunscreen test","lip oil review","mascara wear test","blush swatch",
    # Hair
    "hair oiling routine","heatless curls tutorial","dyson airwrap dupe","purple shampoo review","keratin treatment vlog",
    # Fashion
    "uniqlo haul","shein haul try on","h&m new in","zara new collection","muji haul",
    "taobao haul","decathlon haul","capsule wardrobe men","office outfits women","sneaker unboxing",
    # Shopping (general)
    "daiso haul","miniso haul","ikea hacks","amazon must haves","desk setup accessories",
    "study supplies haul","stationery haul","budget tech haul","organizers review","kitchen gadgets review",
    # Gadgets
    "wireless earbuds review","budget microphone review","phone case unboxing","tripod review","led light review",
    # Food / Kitchen
    "air fryer recipe","coffee machine review","blender review","protein snack haul","grocery haul costco",
    # Fitness
    "creatine review","pre workout review","resistance band workout","yoga mat review","home treadmill review",
    # Vlog / Lifestyle
    "get ready with me","room makeover on a budget","cleaning restock","aesthetic room makeover","study vlog haul",
    # SEA / Shopee / Lazada (ID/MY/PH/TH/VN)
    "shopee haul murah","haul shopee indonesia","review produk shopee","barang viral tiktok shopee","lazada haul",
    "shopee haul malaysia","review barang shopee malaysia","korean skincare malaysia","drugstore makeup philippines",
    "shopee haul philippines","lazada haul philippines",
    "รีวิว shopee","haul lazada thailand","รีวิวสกินแคร์ ถูกและดี","haul shopee thailand",
    "đánh giá mỹ phẩm","haul shopee việt nam","review đồ lazada",
    # Hashtag-y
    "#unboxing","#haul","#review","#tiktokmademebuyit","#viraltiktok","#shopeehaul",
]


random.shuffle(SEARCH_QUERIES)

channel_cache = {}
def get_channel_stats(channel_id):
    if channel_id in channel_cache:
        return channel_cache[channel_id]
    try:
        res = safe_execute(lambda: youtube.channels().list(
            part="snippet,statistics",
            id=channel_id
        ))
        item = res["items"][0]
        stats = item["statistics"]
        snippet = item["snippet"]
        result = {
            "channelPublishedAt": snippet.get("publishedAt", ""),
            "subscriberCount": int(stats.get("subscriberCount", 0)),
            "channelVideoCount": int(stats.get("videoCount", 0)),
            "channelViewCount": int(stats.get("viewCount", 0))
        }
        channel_cache[channel_id] = result
        return result
    except:
        return {
            "channelPublishedAt": "",
            "subscriberCount": 0,
            "channelVideoCount": 0,
            "channelViewCount": 0
        }

results = []
seen_ids = set()
track_time = datetime.utcnow().isoformat("T") + "Z"
master_path = "data/tracking/discovered_full_metadata.csv"
if os.path.exists(master_path):
    seen_ids = set(pd.read_csv(master_path)["video_id"].unique())

MAX_VIDEOS = 1000
video_limit_reached = False

def discover(query, max_pages=8):
    video_ids = []
    next_page_token = None
    published_after = (datetime.utcnow() - timedelta(days=2)).isoformat("T") + "Z"
    for _ in range(max_pages):
        res = safe_execute(lambda: youtube.search().list(
            q=query,
            part="id,snippet",
            maxResults=50,
            type="video",
            videoDuration="short",
            order="date",
            pageToken=next_page_token,
            publishedAfter=published_after
        ))
        video_ids += [item["id"]["videoId"] for item in res.get("items", [])]
        next_page_token = res.get("nextPageToken")
        if not next_page_token:
            break
    return video_ids

for query in SEARCH_QUERIES:
    if video_limit_reached:
        break
    try:
        ids = discover(query)
        ids = [vid for vid in ids if vid not in seen_ids]
        if not ids:
            continue

        if len(results) + len(ids) > MAX_VIDEOS:
            ids = ids[:MAX_VIDEOS - len(results)]
            video_limit_reached = True

        videos = []
        for i in range(0, len(ids), 50):
            batch = ids[i:i+50]
            try:
                res = safe_execute(lambda: youtube.videos().list(
                    part="snippet,statistics,contentDetails",
                    id=",".join(batch)
                ))
                videos.extend(res["items"])
            except HttpError as e:
                print(f"[!] Batch failed for {query}: {e}")

        for video in videos:
            vid = video["id"]
            snippet = video["snippet"]
            stats = video.get("statistics", {})
            content = video["contentDetails"]
            published_at_str = snippet.get("publishedAt", "")
            if not published_at_str:
                continue
            published_at = datetime.strptime(published_at_str, "%Y-%m-%dT%H:%M:%SZ")
            if published_at < datetime.utcnow() - timedelta(hours=36):
                continue  # skip if too old

            channel_id = snippet["channelId"]
            channel_stats = get_channel_stats(channel_id)

            results.append({
                "video_id": vid,
                "title": snippet.get("title", ""),
                "description": snippet.get("description", ""),
                "tags": "|".join(snippet.get("tags", [])) if "tags" in snippet else "",
                "publishedAt": published_at_str,
                "channelId": channel_id,
                "channelTitle": snippet.get("channelTitle", ""),
                "categoryId": snippet.get("categoryId", ""),
                "duration": content.get("duration", ""),
                "definition": content.get("definition", ""),
                "caption": content.get("caption", ""),
                "viewCount": int(stats.get("viewCount", 0)),
                "likeCount": int(stats.get("likeCount", 0)),
                "commentCount": int(stats.get("commentCount", 0)),
                "subscriberCount": channel_stats["subscriberCount"],
                "channelPublishedAt": channel_stats["channelPublishedAt"],
                "channelVideoCount": channel_stats["channelVideoCount"],
                "channelViewCount": channel_stats["channelViewCount"],
                "query": query,
                "track_timestamp": track_time
            })
            seen_ids.add(vid)

    except HttpError as e:
        print(f"[!] Failed for query {query}: {e}")

# Save to new batch folder in data/snapshots
timestamp = datetime.utcnow().strftime("%Y%m%d")

# Resolve path from root
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
snapshots_dir = os.path.join(ROOT_DIR, "data", "snapshots")
batch_dir = os.path.join(snapshots_dir, f"batch_{timestamp}")
os.makedirs(batch_dir, exist_ok=True)

# Save discovered metadata
df_new = pd.DataFrame(results)
run_output_path = os.path.join(batch_dir, f"discovered_metadata_{timestamp}.csv")
df_new.to_csv(run_output_path, index=False)

# Save to master discovered_full_metadata.csv
master_path = os.path.join(ROOT_DIR, "data", "tracking", "discovered_full_metadata.csv")
os.makedirs(os.path.dirname(master_path), exist_ok=True)

if os.path.exists(master_path):
    df_master = pd.read_csv(master_path)
    df_all = pd.concat([df_master, df_new]).drop_duplicates("video_id")
else:
    df_all = df_new
df_all.to_csv(master_path, index=False)

print(f"✅ Discovery complete. {len(df_new)} new videos saved to {run_output_path}")

# API Key Usage Summary
print("\n📊 API Key Usage Summary:")
for i, key in enumerate(api_keys):
    print(f"  🔑 Key {i+1} ({key[:10]}...): {api_usage_count[i]} calls")
