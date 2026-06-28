# Data ingestion — Professional Table Tennis Match Data

Collects ITTF/WTT professional match data (senior level only) from multiple public APIs.
No login required. All endpoints are publicly accessible.

## Quick start

```bash
# Install dependencies
pip install requests beautifulsoup4 brotli playwright
playwright install chromium

# 1. Smoke test — verify all endpoints
python -m data_ingestion.smoke_test

# 2. Fetch rankings (top 2000 men + women)
python -m data_ingestion.ittf_api  # see ingest_top2000()

# 3. Fetch player profiles
python data_ingestion/fetch_profiles.py

# 4. Fetch recent matches (2022-2026, event-based)
python data_ingestion/fetch_recent_matches.py

# 5. Fetch event names (requires Playwright browser session)
python data_ingestion/fetch_event_names.py
```

## Data sources

| Source | Endpoint | Auth | What we get |
|---|---|---|---|
| WTT CDN | `azurefd.net/ranking/SEN_SINGLES.json` | Origin/Referer headers | Top 100 rankings |
| WTT API Gateway | `azure-api.net` | API keys (public, embedded in WTT website JS) | Rankings 101+, all players DB, events, matches |
| ITTF Ranking | `ranking.ittf.com` | None | Player profiles, old match history (2019-2021) |
| WTT Live Events | `liveeventsapi.worldtabletennis.com` | Browser session (Playwright) | Event names |

### The API keys

Found in the WTT website's public JavaScript. They are Azure API Management subscription keys
used for routing and rate limiting — not authentication. Equivalent to a public Google Maps API key.

```python
API_KEYS = {
    "apikey": "2bf8b222-532c-4c60-8ebe-eb6fdfebe84a",
    "secapimkey": "S_WTT_882jjh7basdj91834783mds8j2jsd81",
}
```

## Pipeline details

### 1. Rankings (`ittf_api.py`)
- Top 100 from CDN (fast, brotli-compressed)
- Ranks 101+ from API Gateway, paginated in chunks of 100
- Stops when API returns empty — that's the full ranking depth (~1260 men, ~952 women)

### 2. Player profiles (`fetch_profiles.py`)
- For each ranked player: `ranking.ittf.com/public/s/player/profile/{id}`
- Returns: bio (name, country, handedness, grip), ranking history (`LastPos`, `BestPos`),
  yearly win/loss stats (singles, doubles, team)
- Checkpoints every 100 players — abort-safe

### 3. Old matches 2019-2021 (`ittf_api.py`)
- Per-player: `ranking.ittf.com/public/s/player/matches/{id}`
- Returns game-by-game scores (`Splits` with `Result` + `IsWinner`), tournament metadata
- Stops at mid-2021 — ITTF paywalled newer data on this endpoint

### 4. Recent matches 2022-2026 (`fetch_recent_matches.py`)
- Scans event IDs 2500-3400 on `azure-api.net/internalttu/Matches/GetMatches`
- ~457 events found with match data
- Two-phase: scan (fast check) → fetch (download all matches per event)
- Checkpoints every 50 events — abort-safe

### 5. Event names (`fetch_event_names.py`)
- Uses Playwright to establish a browser session, then calls `liveeventsapi.worldtabletennis.com/api/cms/GetEventName/{id}`
- Only works with a browser session (plain HTTP returns 422)
- Maps event IDs to human-readable tournament names

## Data files produced

```
data/raw/
  rankings_men_singles.json      — 1,260 current men's rankings
  rankings_women_singles.json    — 952 current women's rankings
  all_players.json               — 56K player records (global database)
  player_profiles.json           — 2,212 player profiles with stats
  event_names.json               — 457 event ID → tournament name mappings
  recent_matches/                — per-event match JSON files (457 events)
  recent_matches_all.json        — merged recent matches

data/processed/
  senior_matches.json            — 50K deduplicated senior-level matches (2019-2026)
```

## What's excluded

- **Youth matches** — U11/U13/U15/U17/U19 events removed. Only senior level kept.
- **Test/simulation events** — filtered out by name.
- **Pre-2019 matches** — only 216 matches from 2004/2009 exist in the API.

## Sources considered but rejected

| Source | Reason |
|---|---|
| `results.ittf.link` | Login wall — requires username/password |
| `ratingscentral.com` | Amateur/regional club data only. Zero pro ITTF overlap |
| Historical rankings endpoint | `ranking.ittf.com/public/s/ranking/list` returns permanent 500 (server down) |
