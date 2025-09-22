import os
import time
from datetime import datetime

# CONFIGURATION 
TEST_MODE = False  # Set to False when ready for full run

#Tes tmode to check if snapshots work
if TEST_MODE:
    NUM_RUNS = 2
    WAIT_INTERVAL = 1 * 60  # 1 minute 
    print(" Running TEST MODE (2 snapshots in 1 min)")
else:
    NUM_RUNS = 9
    WAIT_INTERVAL = 6 * 60 * 60  # 6 hours
    print("Starting 48-hour scraper schedule...")

# RUN SCHEDULE
for i in range(NUM_RUNS):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{i + 1}/{NUM_RUNS}] Running snapshot at {current_time}")
    
    exit_code = os.system("python scraper.py")
    if exit_code != 0:
        print(f"❌ scraper.py failed at run {i + 1}, exit code {exit_code}")
    else:
        print(f"✔️ Snapshot {i + 1} completed successfully.")

    if i < NUM_RUNS - 1:
        print(f" Waiting {WAIT_INTERVAL // 60} minutes until next snapshot...")
        time.sleep(WAIT_INTERVAL)

print(f"\n✅ All {NUM_RUNS} snapshots complete.")
