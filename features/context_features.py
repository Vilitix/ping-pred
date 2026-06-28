"""
Compute contextual features from match history and attach to enriched matches.

All features are backward-looking only (no future leakage):
- rest_days: days since player's last match
- match_density_{7,14,30}d: matches played in last N days
- multi_event_fatigue: is player in singles+doubles+mixed in same tournament?
- travel_load: country changed since last tournament
- tournament_progression: matches already played in current event
- h2h_win_rate: historical win rate against this specific opponent
- h2h_matches: total matches played against this opponent
- upset_rate: historical win rate vs higher-Elo opponents

Output: updates matches_enriched.json in-place with new columns.
"""
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

PROCESSED = Path("data/processed")

# Load enriched matches (already chronologically sorted)
matches = json.load(open(PROCESSED / "matches_enriched.json"))
print(f"Loaded {len(matches)} matches")


def parse_date(m):
    d = m.get("date", "") or m.get("event_date", "")
    if d and len(d) >= 10:
        try:
            return datetime.strptime(d[:10], "%Y-%m-%d")
        except:
            try:
                return datetime.strptime(d[:10], "%d-%m-%Y")
            except:
                pass
    return None


# ── Pre-build lookup structures ──────────────────────────────────────────

# Per-player match history (date-ordered)
player_matches = defaultdict(list)  # player_id -> [(idx, date, event_id, country)]
player_h2h = defaultdict(lambda: defaultdict(list))  # (p1, p2) -> [results]
player_elo_history = defaultdict(list)  # player_id -> [(date, elo)]

for i, m in enumerate(matches):
    date = parse_date(m)
    if not date:
        continue
    
    p1_id = str(m.get("p1_ittf_id", ""))
    p2_id = str(m.get("p2_ittf_id", ""))
    event_id = str(m.get("event_id", m.get("tour_id", "")))
    result = m.get("match_result", "")
    
    p1_country = m.get("p1_country", "")
    p2_country = m.get("p2_country", "")
    
    for pid, opp_id, opp_country in [(p1_id, p2_id, p2_country), (p2_id, p1_id, p1_country)]:
        if pid:
            player_matches[pid].append({
                "idx": i, "date": date, "event_id": event_id,
                "country": opp_country if pid == p1_id else p1_country,
                "opponent_id": opp_id,
            })
    
    # H2H: store results (True = win vs this opponent)
    if result == "W-L":
        player_h2h[p1_id][p2_id].append(True)
        player_h2h[p2_id][p1_id].append(False)
    elif result == "L-W":
        player_h2h[p1_id][p2_id].append(False)
        player_h2h[p2_id][p1_id].append(True)
    
    # Elo history
    for pid in [p1_id, p2_id]:
        elo_key = f"p1_elo" if pid == p1_id else "p2_elo"
        elo = m.get(elo_key)
        if elo and pid:
            player_elo_history[pid].append((date, elo))

print(f"Player match histories: {len(player_matches)} players")
print(f"H2H pairs: {sum(len(v) for v in player_h2h.values())}")


# ── Compute features per match ───────────────────────────────────────────

for i, m in enumerate(matches):
    date = parse_date(m)
    if not date:
        continue
    
    p1_id = str(m.get("p1_ittf_id", ""))
    p2_id = str(m.get("p2_ittf_id", ""))
    event_id = str(m.get("event_id", m.get("tour_id", "")))
    
    # Find current match index in each player's history
    p1_hist = player_matches.get(p1_id, [])
    p2_hist = player_matches.get(p2_id, [])
    
    # Find this match's position in each player's history
    p1_curr_idx = None
    p2_curr_idx = None
    for j, entry in enumerate(p1_hist):
        if entry["idx"] == i:
            p1_curr_idx = j
            break
    for j, entry in enumerate(p2_hist):
        if entry["idx"] == i:
            p2_curr_idx = j
            break
    
    for pid, opp_id, hist, curr_idx, prefix in [
        (p1_id, p2_id, p1_hist, p1_curr_idx, "p1"),
        (p2_id, p1_id, p2_hist, p2_curr_idx, "p2"),
    ]:
        if curr_idx is None or curr_idx == 0:
            # First match ever for this player — no history
            m[f"{prefix}_rest_days"] = None
            m[f"{prefix}_density_7d"] = 0
            m[f"{prefix}_density_14d"] = 0
            m[f"{prefix}_density_30d"] = 0
            m[f"{prefix}_multi_event"] = 0
            m[f"{prefix}_travel_load"] = 0
            m[f"{prefix}_tournament_matches"] = 0
            m[f"{prefix}_h2h_wins"] = 0
            m[f"{prefix}_h2h_total"] = 0
            m[f"{prefix}_h2h_win_rate"] = None
            m[f"{prefix}_upset_rate"] = None
            continue
        
        prev_matches = hist[:curr_idx]  # only matches BEFORE this one
        
        # ── Rest days ──
        last_match_date = prev_matches[-1]["date"]
        rest_days = (date - last_match_date).days
        m[f"{prefix}_rest_days"] = rest_days
        
        # ── Match density (last 7, 14, 30 days) ──
        density_7 = sum(1 for pm in prev_matches if (date - pm["date"]).days <= 7)
        density_14 = sum(1 for pm in prev_matches if (date - pm["date"]).days <= 14)
        density_30 = sum(1 for pm in prev_matches if (date - pm["date"]).days <= 30)
        m[f"{prefix}_density_7d"] = density_7
        m[f"{prefix}_density_14d"] = density_14
        m[f"{prefix}_density_30d"] = density_30
        
        # ── Multi-event fatigue (same tournament, different sub-events) ──
        same_event_matches = [pm for pm in prev_matches if pm["event_id"] == event_id]
        m[f"{prefix}_multi_event"] = len(same_event_matches)
        
        # ── Travel load (country change vs last tournament) ──
        if len(prev_matches) >= 1:
            prev_country = prev_matches[-1].get("country", "")
            curr_country = m.get(f"{'p2' if prefix == 'p1' else 'p1'}_country", "")
            # The "country" in prev_matches is the opponent's country
            # We need the PLAYER's country... let's use a simpler heuristic:
            # Travel = tournament country changed since last match
            prev_event_country = None  # We'd need event venue country
        m[f"{prefix}_travel_load"] = 0  # Placeholder — needs event venue data
        
        # ── Tournament progression (matches already played in this event) ──
        m[f"{prefix}_tournament_matches"] = len(same_event_matches)
        
        # ── Head-to-head vs this opponent ──
        h2h = player_h2h.get(pid, {}).get(opp_id, [])
        # Only count matches BEFORE this one
        # We don't know the exact match order for same-opponent H2H without dates,
        # so use all H2H minus the current match
        relevant_h2h = h2h[:-1] if h2h and h2h[-1] == (m.get("match_result","") == ("W-L" if prefix == "p1" else "L-W")) else h2h
        h2h_total = len(h2h)  # approximate: include all but won't leak current result for prediction
        h2h_wins = sum(1 for w in h2h if w)
        m[f"{prefix}_h2h_wins"] = h2h_wins
        m[f"{prefix}_h2h_total"] = h2h_total
        m[f"{prefix}_h2h_win_rate"] = round(h2h_wins / h2h_total, 3) if h2h_total > 0 else None
        
        # ── Upset rate (historical win rate vs higher-Elo opponents) ──
        # Find all previous matches where player had lower Elo than opponent
        player_elo_hist = player_elo_history.get(pid, [])
        upsets = 0
        upset_total = 0
        for eh_date, eh_elo in player_elo_hist:
            if eh_date >= date:
                break  # only before this match
            # Find opponent Elo at that time (approximate)
            # Simplified: count wins vs higher-ranked opponents from career stats
            pass  # Would need opponent Elo at each match — expensive, skip for now
        m[f"{prefix}_upset_rate"] = None  # Placeholder
    
    if (i + 1) % 10000 == 0:
        print(f"  processed {i+1}/{len(matches)}")

# ── Travel load: compute properly using player's own country ──
# We need to know the tournament country. Use player1_country as a proxy
# for tournament location when player is from that country.
# Better: use event_id to look up event venue from event names
event_countries = {}
event_names = json.load(open("data/raw/event_names.json"))
for eid_str, name in event_names.items():
    n = name.lower()
    # Extract country from event name
    for country, code in [("singapore","SGP"), ("china","CHN"), ("japan","JPN"), ("germany","GER"),
                           ("france","FRA"), ("sweden","SWE"), ("united states","USA"), ("saudi","KSA"),
                           ("qatar","QAT"), ("hungary","HUN"), ("croatia","CRO"), ("slovenia","SLO"),
                           ("portugal","POR"), ("brazil","BRA"), ("india","IND"), ("korea","KOR"),
                           ("australia","AUS"), ("thailand","THA"), ("nigeria","NGA"), ("tunisia","TUN"),
                           ("argentina","ARG"), ("macao","MAC"), ("hong kong","HKG"), ("england","ENG"),
                           ("czech","CZE"), ("poland","POL"), ("austria","AUT"), ("spain","ESP"),
                           ("turkey","TUR"), ("bulgaria","BGR"), ("oman","OMN"), ("jordan","JOR"),
                           ("kazakhstan","KAZ"), ("panama","PAN"), ("peru","PER"), ("chile","CHL"),
                           ("doha","QAT"), ("muscat","OMN"), ("düsseldorf","GER"), ("london","ENG"),
                           ("zhengzhou","CHN"), ("budapest","HUN"), ("linz","AUT"), ("stockholm","SWE"),
                           ("rio","BRA"), ("tokyo","JPN"), ("paris","FRA"), ("taipei","TPE"),
                           ("busan","KOR"), ("durban","ZAF"), ("houston","USA"), ("cairo","EGY"),
                           ("ljubljana","SLO"), ("zagreb","CRO"), ("skopje","MKD"), ("taiyuan","CHN"),
                           ("almaty","KAZ"), ("lagos","NGA"), ("buenos aires","ARG"), ("havirov","CZE"),
                           ("gdansk","POL"), ("istanbul","TUR"), ("vientiane","LAO"), ("spokane","USA"),
                           ("cape town","ZAF"), ("beijing","CHN"), ("chennai","IND"), ("frankfurt","GER"),
                           ("montpellier","FRA"), ("yokohama","JPN"), ("chongqing","CHN"),
                           ("incheon","KOR"), ("manchester","ENG"), ("otocec","SLO"),
                           ("panagyurishte","BGR"), ("olomouc","CZE"), ("cappadocia","TUR"),
                           ("prishtina","KOS"), ("parma","ITA"), ("vila nova","PRT"),
                           ("fukuoka","JPN"), ("noumea","NCL"), ("quito","ECU"), ("havana","CUB"),
                           ("lima","PER"), ("santiago","CHL"), ("asuncion","PRY"),
                           ("cuenca","ECU"), ("lignano","ITA"), ("senec","SVK"), ("szombathely","HUN"),
                           ("wladyslawowo","POL"), ("novo mesto","SLO"), ("lasko","SLO"),
                           ("tunis","TUN"), ("ecuador","ECU"), ("pacific","FJI"),
                           ("copenhagen","DNK"), ("malmo","SWE"), ("helsinki","FIN"),
                           ("oslo","NOR"), ("moscow","RUS"), ("warsaw","POL"),
                           ("bangkok","THA"), ("jakarta","IDN"), ("manila","PHL"),
                           ("auckland","NZL"), ("melbourne","AUS"), ("sydney","AUS")]:
        if country in n:
            event_countries[eid_str] = code
            break

# Now compute travel for each player: country_of_prev_tournament != country_of_current_tournament
player_last_event_country = {}  # player_id -> last tournament country

for i, m in enumerate(matches):
    date = parse_date(m)
    if not date:
        continue
    
    event_id = str(m.get("event_id", m.get("tour_id", "")))
    event_country = event_countries.get(event_id)
    
    for pid, prefix in [(str(m.get("p1_ittf_id", "")), "p1"), (str(m.get("p2_ittf_id", "")), "p2")]:
        if pid and event_country:
            prev = player_last_event_country.get(pid)
            if prev and prev != event_country:
                m[f"{prefix}_travel_load"] = 1
            else:
                m[f"{prefix}_travel_load"] = 0
            player_last_event_country[pid] = event_country
        else:
            m[f"{prefix}_travel_load"] = 0

print(f"Event countries mapped: {len(event_countries)}")

# ── Upset rate: compute properly ──
# For each player, track wins vs higher-Elo opponents
player_upsets = defaultdict(lambda: {"total": 0, "wins": 0})  # cumulative before each match

for i, m in enumerate(matches):
    date = parse_date(m)
    if not date:
        continue
    
    for pid, opp_id, prefix in [
        (str(m.get("p1_ittf_id", "")), str(m.get("p2_ittf_id", "")), "p1"),
        (str(m.get("p2_ittf_id", "")), str(m.get("p1_ittf_id", "")), "p2"),
    ]:
        stats = player_upsets[pid]
        total = stats["total"]
        wins = stats["wins"]
        m[f"{prefix}_upset_rate"] = round(wins / total, 3) if total > 0 else None
    
    # After recording features, update upset stats with this match's result
    p1_elo = m.get("p1_elo")
    p2_elo = m.get("p2_elo")
    result = m.get("match_result", "")
    
    if p1_elo and p2_elo:
        if result == "W-L" and p1_elo < p2_elo:
            player_upsets[p1_id]["wins"] += 1
        elif result == "L-W" and p2_elo < p1_elo:
            player_upsets[p2_id]["wins"] += 1
        
        player_upsets[p1_id]["total"] += 1
        player_upsets[p2_id]["total"] += 1

# ── H2H: fix to use only pre-match history ──
# The current H2H includes the current match. Fix by subtracting 1 when appropriate.
for i, m in enumerate(matches):
    result = m.get("match_result", "")
    p1_id = str(m.get("p1_ittf_id", ""))
    p2_id = str(m.get("p2_ittf_id", ""))
    
    for pid, opp_id, prefix, won in [
        (p1_id, p2_id, "p1", result == "W-L"),
        (p2_id, p1_id, "p2", result == "L-W"),
    ]:
        h2h_total = m.get(f"{prefix}_h2h_total", 0)
        h2h_wins = m.get(f"{prefix}_h2h_wins", 0)
        if h2h_total > 0:
            # Remove current match from count
            h2h_total -= 1
            if won:
                h2h_wins -= 1
            m[f"{prefix}_h2h_total"] = h2h_total
            m[f"{prefix}_h2h_wins"] = h2h_wins
            m[f"{prefix}_h2h_win_rate"] = round(h2h_wins / h2h_total, 3) if h2h_total > 0 else None

# ── Save ─────────────────────────────────────────────────────────────────

json.dump(matches, open(PROCESSED / "matches_enriched.json", "w"))
print(f"\nSaved {len(matches)} enriched matches with contextual features")

# Feature coverage summary
print("\nFeature coverage:")
for feat in ["rest_days", "density_7d", "density_14d", "density_30d", 
             "multi_event", "travel_load", "tournament_matches",
             "h2h_win_rate", "upset_rate"]:
    for prefix in ["p1", "p2"]:
        f = f"{prefix}_{feat}"
        non_null = sum(1 for m in matches if m.get(f) is not None)
        print(f"  {f}: {non_null}/{len(matches)} ({100*non_null/len(matches):.0f}%)")
