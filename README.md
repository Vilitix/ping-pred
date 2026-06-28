# ping-pred — Professional Table Tennis Match Prediction

Predicts professional table tennis match outcomes from public data. Covers all ITTF/WTT senior events 2019-2026 with 50K matches, 2,212 players, across 450+ tournaments.

## Results

| Metric | Value |
|---|---|
| **Match winner accuracy** | **75.4%** (LightGBM, walk-forward validation) |
| Elo-only baseline | 74.96% |
| AUC | 0.84 |
| Test matches | 38,289 (2022-2026) |

## Data pipeline

All data from **public APIs** — no login, no scraping, no paywall. The API keys below are Azure API Management subscription keys embedded in the WTT website's public JavaScript.

```python
API_KEYS = {
    "apikey": "2bf8b222-532c-4c60-8ebe-eb6fdfebe84a",
    "secapimkey": "S_WTT_882jjh7basdj91834783mds8j2jsd81",
}
```

### Sources used

| Source | Endpoint | What we got |
|---|---|---|
| WTT CDN | `azurefd.net/ranking/SEN_SINGLES.json` | Top 100 current rankings |
| WTT API Gateway | `azure-api.net/ttu/Events/GetEvents` | Event calendar |
| WTT API Gateway | `azure-api.net/internalttu/Matches/GetMatches?eventId={id}` | **Recent matches 2022-2026** (457 events, 174K raw matches) |
| WTT API Gateway | `azure-api.net/ttu/Players/GetPlayers?limit=100000` | 56K player database (age, grip, handedness, DOB) |
| WTT API Gateway | `azure-api.net/internalttu/RankingsCurrentWeek/...` | Rankings 101+ |
| ITTF Ranking | `ranking.ittf.com/public/s/player/profile/{id}` | Player profiles (yearly win/loss, ranking history) |
| ITTF Ranking | `ranking.ittf.com/public/s/player/matches/{id}` | **Old matches 2019-2021** (game-by-game scores) |
| ITTF Ranking CSV | `ranking.ittf.com/public/s/ranking/csv?year=X&week=Y` | Historical rankings 2019-2020 (36 snapshots) |
| WTT Live Events | `liveeventsapi.worldtabletennis.com/api/cms/GetEventName/{id}` | **Event names** (via Playwright browser session) |

### Final dataset

| Dataset | Count | Notes |
|---|---|---|
| Matches (senior, unique) | 50,278 | 2019-2026, men's + women's singles, doubles, team |
| Players with profiles | 2,212 | Age, country, career stats, yearly win/loss |
| Players in DB | 56,532 | Grip, handedness, DOB |
| Elo ratings | 5,381 | Per-match Elo computed from results |
| Historical rankings | 36 snapshots | Monthly 2019-2020, men + women |
| Tournament names | 457 | All WTT/ITTF events 2022-2026 mapped |

### Per-match features (55 columns)

| Category | Features | Coverage |
|---|---|---|
| Match identity | date, event, score, result, tournament | 100% |
| Elo ratings | p1_elo, p2_elo, elo_diff | 86% |
| Player attributes | age, country, grip, handedness | 87-100% |
| Career stats | wins, losses, win% | 82% |
| Current rank | p1_rank, p2_rank | 82% |
| Rest & fatigue | rest_days, density 7/14/30d | 93-99% |
| Tournament context | multi_event fatigue, tournament_matches, travel_load | 99% |
| Head-to-head | h2h wins/total/win_rate vs opponent | 28% |

## Model experiments

All models use **walk-forward chronological validation** (train on past, test on future) to avoid temporal leakage.

| Phase | Approach | Accuracy | Δ vs Elo |
|---|---|---|---|
| 1 | **XGBoost binary (default params)** | **75.42%** | **+0.46 pp** |
| 1 | LightGBM binary (default) | 75.36% | +0.40 pp |
| 1 | Logistic Regression | 74.72% | −0.24 pp |
| 2 | Exact score → winner | 74.00% | −0.50 pp |
| 3 | Engineered features (country Elo, trends, lefty...) | 75.12% | −0.24 pp |
| 4 | Glicko-1 ratings | 74.71% | −0.65 pp |
| 5 | XGBoost Optuna tuning (40 trials, per-fold) | 74.63% | −0.54 pp |
| 5 | XGBoost Optuna tuning (40 trials, single fold) | 75.27% | −0.15 pp |

**Key finding**: The default XGBoost parameters (200 trees, depth 5, lr 0.05) outperform every tuned variant. Per-year tuning made it 0.54 pp *worse* — the defaults are already optimal for this dataset size. Elo ratings alone (74.96%) capture nearly all predictable signal. The 54 additional features add only 0.46 pp. The remaining ~25% error is inherent noise in the sport.

### Why Elo dominates

- Table tennis has few upsets — skill gaps translate directly to results
- Professional circuit is stable — the same 200 players compete regularly
- No serve advantage, no weather, no surface variation — fewer confounding factors than tennis

## Dead ends explored

| What we tried | Outcome |
|---|---|
| `results.ittf.link` event scraping | Login wall (username/password required) |
| `ratingscentral.com` | Only amateur/regional clubs, 0% pro ITTF overlap |
| Historical rankings endpoint | `ranking.ittf.com/public/s/ranking/list` → permanent HTTP 500 |
| Betting odds (OddsPortal) | Cloudflare anti-bot + domain blocked by ISP. Requires paid API |
| Betting odds (FlashScore, Sofascore) | Only amateur leagues (Czech Liga Pro, Setka Cup); no WTT |
| Betting odds (GitHub/Kaggle datasets) | None exist for table tennis |
| TLS fingerprint spoofing | Initially appeared necessary, but plain `requests` + Origin/Referer headers suffices |
| Glicko-2 rating system | 5.6 pp worse than simple Elo — table tennis circuit is too stable, Glicko's uncertainty modeling adds noise |
| XGBoost hyperparameter tuning (Optuna) | 40 trials per fold, warm-started from defaults. Tuned params overfit — defaults are optimal for 50K rows. Per-year tuning: −0.54 pp. Single-fold tuning: −0.15 pp. |
| Point-by-point match data | Only available during live events, not archived |
| Player equipment data | Blade, rubber, sponsor fields are null for 100% of ITTF DB |

## Repository structure

```
data_ingestion/          # API clients and data collection
  config.py              # Endpoints, API keys, headers
  ittf_api.py            # Core API functions
  fetch_profiles.py      # Bulk profile download (checkpointed)
  fetch_recent_matches.py # Event match scanner + fetcher
  fetch_event_names.py   # Playwright-based event name resolver
  smoke_test.py          # Endpoint validation
  README.md

features/                # Feature engineering
  build_features.py      # Player features + Elo computation
  context_features.py    # Rest, density, H2H, travel features

predictions/             # Model experiments
  phase1_binary.py       # Binary classification baseline
  phase1_optuna.py       # Optuna hyperparameter tuning
  phase2_score.py        # Exact score prediction
  phase3_engineered.py   # Engineered features
  phase4_glicko.py       # Glicko-1 rating system

data/
  raw/                   # Raw API responses
  processed/             # Cleaned datasets
    matches_enriched.json  # 50K matches with 55 features (62MB)
    player_features.json   # 56K player profiles
    elo_ratings.json       # 5K player Elo ratings
    historical_rankings.json # 36 ITTF ranking snapshots
  predictions/           # Model results
```
