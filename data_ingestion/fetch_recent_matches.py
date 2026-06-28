#!/usr/bin/env python
"""
Fetch recent WTT match data (2022-2026) — plain requests, no TLS spoofing needed.
Just requires Origin/Referer headers + API keys.

Scan: ~900 event IDs (2500-3400), ~3s each = ~45 min  
Fetch: ~400 events with matches, ~5s each = ~35 min
Total: ~80 min with checkpoints every 50 events.
"""
import json, time, logging, sys
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("recent")

# Session with retry
session = requests.Session()
retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=5, pool_maxsize=5))
session.headers.update({
    "apikey": "2bf8b222-532c-4c60-8ebe-eb6fdfebe84a",
    "secapimkey": "S_WTT_882jjh7basdj91834783mds8j2jsd81",
    "Origin": "https://www.worldtabletennis.com",
    "Referer": "https://www.worldtabletennis.com/",
})

MATCHES_URL = "https://wttcmsapigateway-new.azure-api.net/internalttu/Matches/GetMatches"
OUT_DIR = Path("data/raw/recent_matches")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_FILE = Path("data/raw/recent_progress.json")

EID_START = 2500
EID_END = 3400
CHECKPOINT_EVERY = 50


def load_progress():
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text())
    return {"fetched": [], "errors": [], "scan_done": False, "scan_pos": EID_START, "to_fetch": []}


def save_progress(p):
    PROGRESS_FILE.write_text(json.dumps(p))


def normalize(m: dict) -> dict:
    return {
        "event_id": m.get("EventId"),
        "match_id": m.get("MatchId"),
        "sub_event": m.get("SubEventCode"),
        "match_name": m.get("MatchName"),
        "scheduled": m.get("ScheduledStartDateTime"),
        "match_score": m.get("MatchScore"),
        "match_result": m.get("MatchResult"),
        "player1_id": m.get("Player1Id"),
        "player1_name": m.get("Player1Name"),
        "player1_country": m.get("Player1CountryCode"),
        "player2_id": m.get("Player2Id"),
        "player2_name": m.get("Player2Name"),
        "player2_country": m.get("Player2CountryCode"),
    }


def main():
    progress = load_progress()
    fetched = set(progress["fetched"])

    # --- Phase 1: scan ---
    scan_pos = progress.get("scan_pos", EID_START)
    to_fetch = progress.get("to_fetch", [])

    if not progress.get("scan_done"):
        log.info(f"Phase 1: scanning {scan_pos}-{EID_END}...")
        for eid in range(scan_pos, EID_END + 1):
            if str(eid) in fetched:
                continue
            try:
                r = session.get(f"{MATCHES_URL}?eventId={eid}", timeout=30)
                if r.status_code == 200:
                    data = r.json()
                    if data.get("Result"):
                        to_fetch.append(eid)
            except Exception as e:
                pass  # skip timeouts/errors

            if (eid - EID_START) % CHECKPOINT_EVERY == 0:
                progress["scan_pos"] = eid + 1
                progress["to_fetch"] = to_fetch
                save_progress(progress)
                log.info(f"  [{eid}/{EID_END}] found {len(to_fetch)} events so far")

        progress["scan_done"] = True
        progress["to_fetch"] = to_fetch
        save_progress(progress)

    to_fetch = [e for e in to_fetch if str(e) not in fetched]
    log.info(f"Phase 1 done: {len(to_fetch)} events to fetch ({len(fetched)} already done)")

    # --- Phase 2: fetch ---
    for i, eid in enumerate(to_fetch):
        try:
            r = session.get(f"{MATCHES_URL}?eventId={eid}", timeout=60)
            if r.status_code != 200:
                progress["errors"].append(f"{eid}: HTTP {r.status_code}")
                continue

            raw = r.json().get("Result", [])
            normalized = [normalize(m) for m in raw]
            (OUT_DIR / f"{eid}.json").write_text(json.dumps(normalized))
            fetched.add(str(eid))

            log.info(f"[{i+1}/{len(to_fetch)}] event {eid}: {len(raw)} matches")

        except Exception as e:
            log.warning(f"[{i+1}/{len(to_fetch)}] event {eid} FAILED: {e}")
            progress["errors"].append(f"{eid}: {e}")

        if (i + 1) % 20 == 0:
            progress["fetched"] = list(fetched)
            save_progress(progress)

    progress["fetched"] = list(fetched)
    save_progress(progress)

    # --- Merge ---
    all_matches = []
    for f in sorted(OUT_DIR.glob("*.json")):
        all_matches.extend(json.loads(open(f).read()))
    out_path = Path("data/raw/recent_matches_all.json")
    out_path.write_text(json.dumps(all_matches))
    log.info(f"DONE: {len(all_matches)} matches -> {out_path}")


if __name__ == "__main__":
    main()
