"""
Build enriched match dataset with player features, rankings, and Elo ratings.

Output: data/processed/matches_enriched.json
- One row per match with attached player features
- Elo ratings computed sequentially from 2019-2026
- Historical ITTF ranking snapshots merged where available
"""
import json, math, os
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timedelta

PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────

matches = json.load(open(PROCESSED / "senior_matches.json"))
profiles = json.load(open("data/raw/player_profiles.json"))
rankings_current = json.load(open("data/raw/rankings_men_singles.json")) + \
                   json.load(open("data/raw/rankings_women_singles.json"))
all_players = json.load(open("data/raw/all_players.json"))
hist_rankings = json.load(open("data/raw/historical_rankings.json"))

print(f"Loaded: {len(matches)} matches, {len(profiles)} profiles, "
      f"{len(rankings_current)} current rankings, {len(all_players)} players DB, "
      f"{len(hist_rankings)} historical ranking snapshots")

# ── 2. Build player feature table ─────────────────────────────────────────

player_features = {}

# From all_players DB (grip, handedness, DOB for age)
for p in all_players:
    pid = str(p.get("IttfId", ""))
    if not pid:
        continue
    dob_str = p.get("DOB") or p.get("Player1DOB") or p.get("DateOfBirth")
    dob = None
    if dob_str and dob_str not in ("null", "None", "", None):
        for fmt in ["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"]:
            try:
                dob = datetime.strptime(dob_str[:10], fmt)
                break
            except:
                pass
    player_features[pid] = {
        "ittf_id": pid,
        "name": p.get("PlayerName") or p.get("PlayerFamilyNameFirst", ""),
        "country": p.get("CountryCode") or p.get("OrganizationCode", ""),
        "gender": p.get("Gender", ""),
        "grip": p.get("Grip") or None,
        "handedness": p.get("Handedness") or None,
        "playing_style": p.get("PlayingStyle") or None,
        "dob": dob.isoformat()[:10] if dob else None,
    }

# Add profile data (yearly stats, ranking history)
for pid, prof in profiles.items():
    if pid not in player_features:
        player_features[pid] = {"ittf_id": pid}
    
    pdata = prof.get("player", {})
    player_features[pid].update({
        "name": player_features[pid].get("name") or pdata.get("Name", ""),
        "country": player_features[pid].get("country") or pdata.get("Org", ""),
        "gender": player_features[pid].get("gender") or pdata.get("Gender", ""),
    })
    
    # Yearly win/loss (singles)
    stats = prof.get("stats", {})
    indiv = stats.get("indiv", {})
    yearly_stats = {}
    for entry in indiv.get("byYear", []):
        y = entry.get("Year")
        if y:
            yearly_stats[y] = {
                "wins": int(entry.get("wins", 0)),
                "losses": int(entry.get("loses", 0)),
                "tournaments": int(entry.get("tournaments", 0)),
                "win_pct": float(entry.get("winsPerc", 0) or 0),
            }
    player_features[pid]["yearly_stats"] = yearly_stats
    
    # Career totals
    totals = indiv.get("totals", {})
    player_features[pid]["career_singles"] = {
        "wins": int(totals.get("wins", 0)),
        "losses": int(totals.get("loses", 0)),
        "tournaments": int(totals.get("tournaments", 0)),
        "win_pct": float(totals.get("winsPerc", 0) or 0),
    }

# Add current ranking
current_rank = {}
for r in rankings_current:
    pid = str(r.get("IttfId", ""))
    if pid:
        current_rank[pid] = {
            "rank": int(r.get("CurrentRank", 0)),
            "points": int(r.get("RankingPointsCareer") or 0),
            "country": r.get("CountryCode", ""),
        }
        if pid in player_features:
            player_features[pid]["current_rank"] = current_rank[pid]["rank"]
            player_features[pid]["current_points"] = current_rank[pid]["points"]

# Add age at reference date
def age_at(dob_str, ref_date):
    if not dob_str:
        return None
    try:
        dob = datetime.strptime(dob_str, "%Y-%m-%d")
        return (ref_date - dob).days / 365.25
    except:
        return None

print(f"Player features: {len(player_features)} players")
has_rank = sum(1 for p in player_features.values() if p.get("current_rank"))
has_stats = sum(1 for p in player_features.values() if p.get("yearly_stats"))
has_grip = sum(1 for p in player_features.values() if p.get("grip"))
print(f"  with current rank: {has_rank}")
print(f"  with yearly stats: {has_stats}")
print(f"  with grip/handedness: {has_grip}")

# ── 3. Sort matches chronologically ───────────────────────────────────────

def parse_date(m):
    d = m.get("date", "")
    if d and len(d) >= 10:
        try:
            return datetime.strptime(d[:10], "%Y-%m-%d")
        except:
            pass
    return datetime(2000, 1, 1)

matches.sort(key=parse_date)

# ── 4. Compute Elo ratings ────────────────────────────────────────────────

ELO_K = 32       # standard K-factor
ELO_BASE = 1500  # starting Elo
ELO_SCALE = 400  # logistic scale

elo_ratings = {}  # player_id -> current Elo
elo_history = defaultdict(list)  # player_id -> [(date, elo, match_count)]

def elo_prob(elo_a, elo_b):
    return 1.0 / (1.0 + math.pow(10, (elo_b - elo_a) / ELO_SCALE))

def update_elo(winner_elo, loser_elo, k=ELO_K):
    prob_win = elo_prob(winner_elo, loser_elo)
    new_winner = winner_elo + k * (1 - prob_win)
    new_loser = loser_elo + k * (0 - (1 - prob_win))  # = loser_elo - k * prob_win
    return round(new_winner, 1), round(new_loser, 1)

# Seed Elo from historical ITTF rankings where available
# Map ITTF ranking position to approximate Elo
def ittf_rank_to_elo(rank, total_players=1500):
    """Approximate Elo from ranking position (higher rank = higher Elo)."""
    if rank <= 0:
        return ELO_BASE
    # Top player ~2200, bottom ~1000
    percentile = rank / total_players
    return round(ELO_BASE + 700 * (1 - percentile))

# Seed from earliest historical snapshot (2019 W1)
for key, rows in hist_rankings.items():
    if "2019_W1" in key:
        for r in rows:
            pid = str(r.get("ID", ""))
            rank = int(r.get("Rank", 0))
            if pid and pid not in elo_ratings:
                elo_ratings[pid] = ittf_rank_to_elo(rank)

print(f"\nElo seeded: {len(elo_ratings)} players from 2019 W1 rankings")

# Also seed from current rankings if player not yet seeded
for pid, data in current_rank.items():
    if pid not in elo_ratings:
        elo_ratings[pid] = ittf_rank_to_elo(data["rank"])

print(f"Elo after current rankings seeding: {len(elo_ratings)} players")

# Process matches in order, updating Elo
elo_before = {}  # match_idx -> {p1_elo, p2_elo}

for m in matches:
    players = m.get("players", [])
    if len(players) < 2:
        continue
    
    p1_id = str(players[0].get("ittf_id", ""))
    p2_id = str(players[1].get("ittf_id", ""))
    
    if not p1_id or not p2_id:
        continue
    
    # Get or init Elo
    if p1_id not in elo_ratings:
        elo_ratings[p1_id] = ELO_BASE
    if p2_id not in elo_ratings:
        elo_ratings[p2_id] = ELO_BASE
    
    # Determine winner
    result = m.get("match_result", "")
    if result == "W-L":
        winner_id, loser_id = p1_id, p2_id
    elif result == "L-W":
        winner_id, loser_id = p2_id, p1_id
    else:
        # Old matches: check per-player winner flag
        p1_winner = players[0].get("winner", False)
        p2_winner = players[1].get("winner", False)
        if p1_winner and not p2_winner:
            winner_id, loser_id = p1_id, p2_id
        elif p2_winner and not p1_winner:
            winner_id, loser_id = p2_id, p1_id
        else:
            continue  # can't determine winner, skip Elo update
    
    # Store pre-match Elo
    m["elo_p1"] = elo_ratings[p1_id]
    m["elo_p2"] = elo_ratings[p2_id]
    m["elo_diff"] = elo_ratings[p1_id] - elo_ratings[p2_id]
    
    # Update Elo
    new_winner, new_loser = update_elo(elo_ratings[winner_id], elo_ratings[loser_id])
    elo_ratings[winner_id] = new_winner
    elo_ratings[loser_id] = new_loser

print(f"Elo computed for {sum(1 for m in matches if 'elo_p1' in m)} matches")
print(f"Final Elo range: {min(elo_ratings.values()):.0f} - {max(elo_ratings.values()):.0f}")

# Show top 10 Elo players
top_elo = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)[:10]
print("\nTop 10 Elo:")
for pid, elo in top_elo:
    name = player_features.get(pid, {}).get("name", "?")
    print(f"  {elo:.0f} - {name} ({pid})")

# ── 5. Attach player features to matches ──────────────────────────────────

for m in matches:
    players = m.get("players", [])
    m["event_date"] = m.get("date", "")
    ref_date = parse_date(m)
    
    for i, p in enumerate(players):
        pid = str(p.get("ittf_id", ""))
        prefix = f"p{i+1}"
        feats = player_features.get(pid, {})
        
        # Basic
        m[f"{prefix}_name"] = p.get("name") or feats.get("name", "")
        m[f"{prefix}_country"] = p.get("country") or feats.get("country", "")
        m[f"{prefix}_ittf_id"] = pid
        
        # Age at match date
        dob = feats.get("dob")
        m[f"{prefix}_age"] = round(age_at(dob, ref_date), 1) if dob else None
        
        # Equipment
        m[f"{prefix}_grip"] = feats.get("grip")
        m[f"{prefix}_handedness"] = feats.get("handedness")
        
        # Current rank at match time (approximate from Elo)
        m[f"{prefix}_elo"] = elo_ratings.get(pid)
        
        # Ranking points if available
        m[f"{prefix}_rank"] = current_rank.get(pid, {}).get("rank")
        
        # Career stats
        career = feats.get("career_singles", {})
        m[f"{prefix}_career_wins"] = career.get("wins")
        m[f"{prefix}_career_losses"] = career.get("losses")
        m[f"{prefix}_career_win_pct"] = career.get("win_pct")
        
        # Yearly stats for match year
        match_year = str(ref_date.year) if ref_date.year > 2000 else None
        yearly = feats.get("yearly_stats", {})
        if match_year:
            ys = yearly.get(match_year) or yearly.get(int(match_year))
        else:
            ys = None
        if ys:
            m[f"{prefix}_year_wins"] = ys["wins"]
            m[f"{prefix}_year_losses"] = ys["losses"]
            m[f"{prefix}_year_win_pct"] = ys["win_pct"]

# ── 6. Save ───────────────────────────────────────────────────────────────

# Remove verbose nested structures
for m in matches:
    m.pop("players", None)

json.dump(matches, open(PROCESSED / "matches_enriched.json", "w"))
print(f"\nSaved: {PROCESSED / 'matches_enriched.json'} ({len(matches)} matches)")

# Also save player features table
json.dump(player_features, open(PROCESSED / "player_features.json", "w"))
print(f"Saved: {PROCESSED / 'player_features.json'} ({len(player_features)} players)")

# Save Elo ratings
json.dump(elo_ratings, open(PROCESSED / "elo_ratings.json", "w"))
print(f"Saved: {PROCESSED / 'elo_ratings.json'} ({len(elo_ratings)} players)")
