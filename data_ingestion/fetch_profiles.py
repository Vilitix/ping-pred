#!/usr/bin/env python
"""
Fetch player profiles with checkpointing — safe to interrupt and resume.
"""
import json, time, sys, logging
from pathlib import Path
from data_ingestion.ittf_api import fetch_player_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("profiles")

ids_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/player_ids.json")
out_file = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/raw/player_profiles.json")
delay_ms = 1500
batch_log_interval = 100

ids = json.loads(ids_file.read_text())

# Resume from checkpoint
profiles = {}
if out_file.exists():
    try:
        profiles = json.loads(out_file.read_text())
        log.info(f"Resuming: {len(profiles)}/{len(ids)} profiles already fetched")
    except:
        pass

done = set(profiles.keys())
remaining = [pid for pid in ids if pid not in done]
log.info(f"Remaining: {len(remaining)}")

errors = []
for i, pid in enumerate(remaining):
    try:
        profiles[pid] = fetch_player_profile(pid)
    except Exception as e:
        log.warning(f"[{i}/{len(remaining)}] {pid} FAILED: {e}")
        errors.append(pid)
    
    if (i + 1) % batch_log_interval == 0:
        log.info(f"[{i+1}/{len(remaining)}] done ({len(errors)} errors)")
        # Checkpoint every batch
        out_file.write_text(json.dumps(profiles))
        log.info(f"  checkpoint saved: {len(profiles)} profiles")
    
    time.sleep(delay_ms / 1000)

# Final save
out_file.write_text(json.dumps(profiles))
log.info(f"DONE: {len(profiles)} profiles, {len(errors)} errors")
if errors:
    Path("data/raw/profile_errors.json").write_text(json.dumps(errors))
