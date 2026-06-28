"""
ITTF/WTT data ingestion for professional table tennis.

Fetches: rankings (top 2000+), player profiles, match history,
historical rankings, and player database.

All endpoints are public. No login required.
"""

import json
import time
import logging
from pathlib import Path
from typing import Optional, Generator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import (
    API_KEYS, BROWSER_HEADERS, ENDPOINTS, RANKING_PARAMS,
    DATA_RAW, DEFAULT_DELAY_MS,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------

def _make_session() -> requests.Session:
    """Session with retry logic and browser-mimicking headers."""
    s = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.headers.update(BROWSER_HEADERS)
    return s


# ---------------------------------------------------------------------------
# Rankings
# ---------------------------------------------------------------------------

def fetch_top100_rankings(
    ranking_type: str = "SEN",
    category: str = "SINGLES",
    session: Optional[requests.Session] = None,
) -> list[dict]:
    """
    Fetch the top 100 current rankings from the WTT frontdoor CDN.

    Args:
        ranking_type: 'SEN' or 'YOU'
        category: 'SINGLES', 'DOUBLES', etc. (the WTT CDN file name variant)

    Returns:
        List of player ranking dicts. Each has keys like:
        PlayerId, PlayerFamilyName, PlayerGivenName, Ranking, RankingPoints,
        CountryCode, SubEventCode, etc.
    """
    s = session or _make_session()
    url = ENDPOINTS["rankings_top100"].format(type=ranking_type, category=category)
    # Cache-busting query param
    url = f"{url}?q={int(time.time() * 1000)}"
    
    resp = s.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    
    # The CDN returns { "Result": [...] }
    return data.get("Result", [])


def fetch_rankings_range(
    start_rank: int,
    end_rank: int,
    ranking_type: str = "SEN",
    sub_event_code: str = "MS",   # MS = Men's Singles, WS = Women's Singles
    session: Optional[requests.Session] = None,
) -> list[dict]:
    """
    Fetch a slice of rankings (ranks 101+) from the WTT API Gateway.

    Uses the 'GetRankingIndividuals' endpoint. Requires API keys in headers.
    """
    s = session or _make_session()
    url = ENDPOINTS["rankings_remaining_individuals"]
    params = {
        "CategoryCode": ranking_type,
        "SubEventCode": sub_event_code,
        "StartRank": str(start_rank),
        "EndRank": str(end_rank),
        "q": "1",
    }
    headers = {**API_KEYS}
    
    resp = s.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("Result", [])


def fetch_all_rankings(
    ranking_type: str = "SEN",
    gender: str = "M",
    category: str = "S",
    top_n: int | str = "all",
    delay_ms: int = DEFAULT_DELAY_MS,
    session: Optional[requests.Session] = None,
) -> list[dict]:
    """
    Fetch all current rankings up to top_n.

    Args:
        ranking_type: 'SEN' or 'YOU'
        gender: 'M', 'W', 'X' (mixed = doubles only)
        category: 'S' (singles), 'D' (doubles pairs), 'DI' (doubles individual)
        top_n: number of players or 'all'
        delay_ms: throttle between paginated API calls

    Returns:
        Combined list of all fetched ranking entries.
    """
    # Category mapping for CDN filename
    category_file = {"S": "SINGLES", "D": "DOUBLES", "DI": "SINGLES"}[category]
    sub_event_code = f"{gender}{category}"
    
    log.info(f"Fetching rankings: {ranking_type} {gender}{category}")
    
    s = session or _make_session()
    
    # Step 1: top 100 from CDN
    all_rankings = fetch_top100_rankings(ranking_type, category_file, session=s)
    
    # Filter to the specific sub-event (CDN returns all gender/category tabs)
    filtered = [r for r in all_rankings if r.get("SubEventCode") == sub_event_code]
    
    if isinstance(top_n, int) and top_n <= 100:
        return filtered[:top_n]
    
    results = list(filtered)
    
    # Step 2: paginate 101+ from API Gateway
    current_start = 101
    while True:
        end = current_start + 99
        
        log.debug(f"  fetching ranks {current_start}-{end}")
        chunk = fetch_rankings_range(current_start, end, ranking_type, sub_event_code)
        
        if not chunk:
            break
        
        results.extend(chunk)
        
        if isinstance(top_n, int) and len(results) >= top_n:
            break
        
        current_start += 100
        time.sleep(delay_ms / 1000)
    
    if isinstance(top_n, int):
        results = results[:top_n]
    
    log.info(f"  got {len(results)} ranking entries")
    return results


# ---------------------------------------------------------------------------
# Player database
# ---------------------------------------------------------------------------

def fetch_all_players(session: Optional[requests.Session] = None) -> list[dict]:
    """
    Fetch the complete player database from WTT (no auth needed).

    Returns ~10,000 player records with fields:
    IttfId, PlayerFamilyName, PlayerGivenName, PlayerFamilyNameFirst,
    CountryCode, CountryName, Gender, Grip, Handedness, PlayingStyle, etc.
    """
    s = session or _make_session()
    url = ENDPOINTS["all_players"]
    
    log.info("Fetching all players database...")
    resp = s.get(url, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    
    players = data.get("Result", [])
    log.info(f"  got {len(players)} players")
    return players


# ---------------------------------------------------------------------------
# Player profile & match history
# ---------------------------------------------------------------------------

def fetch_player_profile(
    ittf_id: int | str,
    session: Optional[requests.Session] = None,
) -> dict:
    """
    Fetch a single player's profile from ranking.ittf.com.

    Returns dict with:
      - player: { IttfId, Org, Gender, Name, ... }
      - ranking: { LastPos: [...], BestPos: [...] }  (ranking history)
      - stats: { total: [yearly win/loss], indiv: [...], doubles: [...] }
    """
    s = session or _make_session()
    url = ENDPOINTS["player_profile"].format(ittf_id=ittf_id)
    
    resp = s.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_player_matches(
    ittf_id: int | str,
    offset: int = 0,
    size: int = 100,
    include_individual: bool = True,
    include_doubles: bool = False,
    session: Optional[requests.Session] = None,
) -> dict:
    """
    Fetch match history for a player from ranking.ittf.com.

    Args:
        ittf_id: player's ITTF ID
        offset: pagination offset
        size: page size
        include_individual: include singles matches
        include_doubles: include doubles matches

    Returns dict with match records.
    """
    s = session or _make_session()
    ind = "true" if include_individual else "false"
    dbl = "true" if include_doubles else "false"
    
    url = ENDPOINTS["player_matches"].format(ittf_id=ittf_id)
    params = {
        "offset": str(offset),
        "size": str(size),
        "ind": ind,
        "dbl": dbl,
    }
    
    resp = s.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_all_player_matches(
    ittf_id: int | str,
    include_individual: bool = True,
    include_doubles: bool = False,
    page_size: int = 50,
    max_pages: int = 30,
    delay_ms: int = DEFAULT_DELAY_MS,
    session: Optional[requests.Session] = None,
) -> list[dict]:
    """
    Paginate through all matches for a single player.

    Response schema: {"Matches": [...], "Tournaments": [...], "total": N, "offset": 0, "size": M}

    Returns list of match dicts.
    """
    s = session or _make_session()
    all_matches = []
    offset = 0
    
    while offset < max_pages * page_size:
        data = fetch_player_matches(
            ittf_id, offset, page_size, include_individual, include_doubles, session=s
        )
        
        # Response: {"Matches": [...], "total": N, ...}
        matches = data.get("Matches", []) if isinstance(data, dict) else []
        total = data.get("total", 0) if isinstance(data, dict) else 0
        
        if not matches:
            break
        
        all_matches.extend(matches)
        
        if offset + page_size >= total:
            break
        
        offset += page_size
        time.sleep(delay_ms / 1000)
    
    return all_matches


# ---------------------------------------------------------------------------
# Historical rankings
# ---------------------------------------------------------------------------

def fetch_historical_rankings(
    year: int,
    week: int,
    category: str = "SEN",
    gender: str = "M",
    category_type: str = "SINGLES",
    offset: int = 0,
    size: int = 10000,
    session: Optional[requests.Session] = None,
) -> list[dict]:
    """
    Fetch historical rankings for a specific year and week.

    NOTE: This endpoint (ranking.ittf.com/public/s/ranking/list) returns 500
    as of 2026-06. Server-side outage. Use fetch_player_profile() instead —
    each profile includes LastPos/BestPos ranking history arrays.

    Args:
        year: e.g. 2024
        week: ISO week number (1-52)
        category: 'SEN' or 'YOU'
        gender: 'M' or 'W'
        category_type: 'SINGLES' or 'DOUBLES'
        offset: pagination offset
        size: page size (max seems large, try 10000)

    Returns list of ranking entries for that week.

    Raises:
        RuntimeError: endpoint currently down (HTTP 500)
    """
    s = session or _make_session()
    type_gender = f"{gender};{category_type}"
    
    params = {
        "category": category,
        "typeGender": type_gender,
        "year": str(year),
        "week": str(week),
        "offset": str(offset),
        "size": str(size),
    }
    
    resp = s.get(ENDPOINTS["historical_rankings"], params=params, timeout=30)
    if resp.status_code == 500:
        raise RuntimeError(
            "Historical rankings endpoint returns 500 (server down). "
            "Use player profiles for ranking history via fetch_player_profile()."
        )
    resp.raise_for_status()
    return resp.json()


def fetch_historical_rankings_range(
    year: int,
    start_week: int = 1,
    end_week: int = 52,
    category: str = "SEN",
    gender: str = "M",
    category_type: str = "SINGLES",
    delay_ms: int = DEFAULT_DELAY_MS,
) -> dict[int, list[dict]]:
    """
    Fetch historical rankings for a range of weeks in a year.

    Returns dict mapping week_number -> ranking entries.
    """
    results = {}
    for week in range(start_week, end_week + 1):
        log.info(f"  fetching {year} week {week}")
        try:
            data = fetch_historical_rankings(year, week, category, gender, category_type)
            results[week] = data
        except Exception as e:
            log.warning(f"  week {week} failed: {e}")
        time.sleep(delay_ms / 1000)
    return results


# ---------------------------------------------------------------------------
# Bulk ingestion helpers
# ---------------------------------------------------------------------------

def ingest_top2000(
    output_dir: str = DATA_RAW,
    delay_ms: int = DEFAULT_DELAY_MS,
) -> dict:
    """
    Full ingestion: rankings, player profiles, and match history for top 2000.

    Returns dict with paths to saved files.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    saved = {}
    
    # --- 1. Men's singles rankings (top 2000) ---
    log.info("=== Men's singles rankings ===")
    men_rankings = fetch_all_rankings("SEN", "M", "S", top_n=2000, delay_ms=delay_ms)
    men_path = out / "rankings_men_singles.json"
    men_path.write_text(json.dumps(men_rankings, indent=2, ensure_ascii=False))
    saved["men_rankings"] = str(men_path)
    
    # --- 2. Women's singles rankings (top 2000) ---
    log.info("=== Women's singles rankings ===")
    women_rankings = fetch_all_rankings("SEN", "W", "S", top_n=2000, delay_ms=delay_ms)
    women_path = out / "rankings_women_singles.json"
    women_path.write_text(json.dumps(women_rankings, indent=2, ensure_ascii=False))
    saved["women_rankings"] = str(women_path)
    
    # --- 3. All players database ---
    log.info("=== All players database ===")
    all_players = fetch_all_players()
    players_path = out / "all_players.json"
    players_path.write_text(json.dumps(all_players, indent=2, ensure_ascii=False))
    saved["all_players"] = str(players_path)
    
    # --- 4. Collect all unique ITTF IDs from rankings ---
    all_ids: set[str] = set()
    for r in men_rankings + women_rankings:
        pid = r.get("PlayerId") or r.get("IttfId")
        if pid:
            all_ids.add(str(pid))
    log.info(f"Unique player IDs to fetch profiles for: {len(all_ids)}")
    
    # --- 5. Player profiles ---
    log.info("=== Player profiles ===")
    profiles = {}
    profiles_dir = out / "player_profiles"
    profiles_dir.mkdir(exist_ok=True)
    
    for i, pid in enumerate(sorted(all_ids)):
        if i % 100 == 0:
            log.info(f"  profile {i}/{len(all_ids)}")
        try:
            profile = fetch_player_profile(pid)
            profiles[pid] = profile
        except Exception as e:
            log.warning(f"  profile {pid} failed: {e}")
        time.sleep(delay_ms / 1000)
    
    profiles_path = out / "player_profiles.json"
    profiles_path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False))
    saved["player_profiles"] = str(profiles_path)
    
    # --- 6. Match history for each player ---
    log.info("=== Match history ===")
    matches_dir = out / "player_matches"
    matches_dir.mkdir(exist_ok=True)
    match_counts = {}
    
    for i, pid in enumerate(sorted(all_ids)):
        if i % 50 == 0:
            log.info(f"  matches {i}/{len(all_ids)}")
        try:
            player_matches = fetch_all_player_matches(pid, delay_ms=delay_ms)
            match_counts[pid] = len(player_matches)
            (matches_dir / f"{pid}.json").write_text(
                json.dumps(player_matches, indent=2, ensure_ascii=False)
            )
        except Exception as e:
            log.warning(f"  matches {pid} failed: {e}")
        time.sleep(delay_ms / 1000)
    
    counts_path = out / "match_counts.json"
    counts_path.write_text(json.dumps(match_counts, indent=2))
    saved["match_counts"] = str(counts_path)
    saved["player_matches_dir"] = str(matches_dir)
    
    log.info("=== Ingestion complete ===")
    return saved
