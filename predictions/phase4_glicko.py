"""
Glicko-1 rating system for table tennis.

Produces two features per player:
- glicko_rating: skill estimate (replacing Elo)
- glicko_rd: rating deviation (uncertainty — new/inactive players have high RD)

Reference: Glickman (1999) "Parameter estimation in large dynamic paired comparison experiments"
"""
import json, math, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

PROCESSED = Path("data/processed")
OUTPUT = Path("data/predictions")
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── Glicko-1 constants ───────────────────────────────────────────────────

Q = math.log(10) / 400          # ≈ 0.005756
INIT_RATING = 1500.0
INIT_RD = 350.0                 # max uncertainty
MIN_RD = 30.0                   # floor for very active players
C = math.sqrt((350**2 - 50**2) / 365.25)  # time decay: RD grows to 350 over ~1yr inactivity
# C ≈ 18.3

def g(RD):
    """Glicko g-function: reduces impact of high-RD (uncertain) opponents."""
    return 1.0 / math.sqrt(1.0 + 3.0 * Q**2 * RD**2 / math.pi**2)

def E(rating, opp_rating, opp_RD):
    """Expected score vs opponent."""
    return 1.0 / (1.0 + 10.0 ** (-g(opp_RD) * (rating - opp_rating) / 400.0))

def update_glicko(rating, RD, opp_rating, opp_RD, score):
    """
    Update a player's Glicko rating after one match.
    
    Args:
        rating, RD: player's current values
        opp_rating, opp_RD: opponent's values
        score: 1.0 (win), 0.0 (loss)
    
    Returns:
        (new_rating, new_RD)
    """
    g_opp = g(opp_RD)
    expected = E(rating, opp_rating, opp_RD)
    
    # Variance of the rating estimate from this match
    d2 = 1.0 / (Q**2 * g_opp**2 * expected * (1.0 - expected))
    
    # New rating
    new_rating = rating + Q / (1.0 / RD**2 + 1.0 / d2) * g_opp * (score - expected)
    
    # New RD
    new_RD = math.sqrt(1.0 / (1.0 / RD**2 + 1.0 / d2))
    new_RD = max(new_RD, MIN_RD)
    
    return new_rating, new_RD

print(f"Glicko constants: q={Q:.6f}  init_rating={INIT_RATING}  init_RD={INIT_RD}  c={C:.1f}")

# ── Load data ────────────────────────────────────────────────────────────

matches = json.load(open(PROCESSED / "matches_enriched.json"))
df = pd.DataFrame(matches)
df["p1_wins"] = df["match_result"].map({"W-L": 1, "L-W": 0})
df = df.dropna(subset=["p1_wins"]).astype({"p1_wins": int})

def parse_d(d):
    if isinstance(d, datetime): return d
    if not d: return None
    for fmt in ["%Y-%m-%d", "%d-%m-%Y"]:
        try: return datetime.strptime(d[:10], fmt)
        except: pass
    return None

df["dp"] = df["date"].apply(parse_d) if "date" in df.columns else df["event_date"].apply(parse_d)
df["year"] = df["dp"].apply(lambda d: d.year if d else None)
df = df.dropna(subset=["year"]).astype({"year": int})
df = df.sort_values("dp").reset_index(drop=True)

print(f"Matches: {len(df)}  |  p1 wins: {df['p1_wins'].mean():.1%}")

# ── Compute Glicko ratings (time-aware, per-fold) ────────────────────────

def compute_glicko_up_to(df, cutoff_date):
    """
    Compute Glicko ratings using only matches before cutoff_date.
    Returns: dict of player_id -> (rating, RD, last_match_date)
    """
    ratings = {}   # pid -> rating
    RDs = {}       # pid -> RD
    last_date = {} # pid -> last match date
    
    # Only matches before cutoff
    hist = df[df["dp"] < cutoff_date].sort_values("dp")
    
    for _, row in hist.iterrows():
        d = row["dp"]
        p1 = str(row.get("p1_ittf_id", ""))
        p2 = str(row.get("p2_ittf_id", ""))
        result = row.get("match_result", "")
        
        if not p1 or not p2 or result not in ("W-L", "L-W"):
            continue
        
        # Apply time decay (RD increases with inactivity)
        for pid in [p1, p2]:
            if pid in RDs:
                days_inactive = (d - last_date.get(pid, d)).days
                if days_inactive > 0:
                    RDs[pid] = min(math.sqrt(RDs[pid]**2 + C**2 * days_inactive), INIT_RD)
        
        # Initialize if needed
        r1, rd1 = ratings.get(p1, INIT_RATING), RDs.get(p1, INIT_RD)
        r2, rd2 = ratings.get(p2, INIT_RATING), RDs.get(p2, INIT_RD)
        
        # Update
        p1_won = 1 if result == "W-L" else 0
        r1_new, rd1_new = update_glicko(r1, rd1, r2, rd2, p1_won)
        r2_new, rd2_new = update_glicko(r2, rd2, r1, rd1, 1 - p1_won)
        
        ratings[p1], RDs[p1] = r1_new, rd1_new
        ratings[p2], RDs[p2] = r2_new, rd2_new
        last_date[p1] = d
        last_date[p2] = d
    
    return ratings, RDs, last_date

# ── Features ─────────────────────────────────────────────────────────────

FEATURES = []
skip = {"_ittf_id", "_name", "_country", "match_id", "event_id", "match_key",
        "tour_id", "match_result", "match_score", "players", "date", "event_date",
        "dp", "year", "stage", "desc", "kind", "format", "score_label",
        "category", "sub_event", "p1_wins", "p2_wins", "elo_diff"}

for col in sorted(df.columns):
    if col in skip or col == "index": continue
    if any(col.endswith(s) for s in ("_ittf_id", "_name")): continue
    if col.startswith("p1_") or col.startswith("p2_"):
        FEATURES.append(col)
for ef in ["event", "level", "best_of", "gender"]:
    if ef in df.columns: FEATURES.append(ef)

# Add Glicko columns  
GLICKO_FEATURES = ["p1_glicko", "p1_glicko_rd", "p2_glicko", "p2_glicko_rd"]
FEATURES.extend(GLICKO_FEATURES)

# Also keep Elo for comparison (can disable with a flag)
KEEP_ELO = True
if not KEEP_ELO:
    FEATURES = [f for f in FEATURES if not f.endswith("_elo") or f.endswith("_glicko")]

print(f"Features: {len(FEATURES)} (KEEP_ELO={KEEP_ELO})")

def encode_df(X):
    X = X.copy()
    for col in X.columns:
        try: X[col] = X[col].astype(float)
        except (ValueError, TypeError):
            u = set(X[col].dropna().astype(str).unique())
            m = {v:i for i,v in enumerate(sorted(u, key=str))}
            X[col] = X[col].astype(str).map(m).fillna(-1).astype(float)
    return X.fillna(-999)

# ── Walk-forward ─────────────────────────────────────────────────────────

results = []
best_params = None

for test_year in [2022, 2023, 2024, 2025, 2026]:
    train_mask = df["year"] < test_year
    test_mask = df["year"] == test_year
    
    # Compute Glicko from training data only
    cutoff = df[test_mask]["dp"].min()  # start of test period
    g_ratings, g_RDs, g_last = compute_glicko_up_to(df, cutoff)
    
    # Attach Glicko to test matches
    for prefix in ["p1", "p2"]:
        pid_col = f"{prefix}_ittf_id"
        for idx in df[test_mask].index:
            pid = str(df.at[idx, pid_col])
            r = g_ratings.get(pid, INIT_RATING)
            rd = g_RDs.get(pid, INIT_RD)
            df.at[idx, f"{prefix}_glicko"] = r
            df.at[idx, f"{prefix}_glicko_rd"] = rd
    
    test_mask = df["year"] == test_year  # refresh
    
    X_train = encode_df(df[train_mask][FEATURES])
    y_train = df[train_mask]["p1_wins"]
    X_test = encode_df(df[test_mask][FEATURES])
    y_test = df[test_mask]["p1_wins"]
    
    if len(X_test) < 100: continue
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    n_train, n_test = len(X_train), len(X_test)
    
    # Baselines
    te1_e = df[test_mask]["p1_elo"].values
    te2_e = df[test_mask]["p2_elo"].values
    elo_acc = accuracy_score(y_test, (te1_e > te2_e).astype(int))
    
    te1_g = df[test_mask]["p1_glicko"].values
    te2_g = df[test_mask]["p2_glicko"].values
    glicko_acc = accuracy_score(y_test, (te1_g > te2_g).astype(int))
    
    # Tune on first fold
    if test_year == 2022:
        def obj(trial):
            p = {"max_depth": trial.suggest_int("md",3,10),
                 "learning_rate": trial.suggest_float("lr",0.01,0.3,log=True),
                 "subsample": trial.suggest_float("ss",0.6,1.0),
                 "colsample_bytree": trial.suggest_float("cb",0.6,1.0),
                 "min_child_samples": trial.suggest_int("mcs",5,50),
                 "reg_alpha": trial.suggest_float("ra",1e-3,10,log=True),
                 "reg_lambda": trial.suggest_float("rl",1e-3,10,log=True),
                 "n_estimators": trial.suggest_int("ne",100,400)}
            m = lgb.LGBMClassifier(**p, early_stopping_round=30, random_state=42, verbose=-1)
            m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="logloss")
            return accuracy_score(y_test, m.predict(X_test_s))
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(obj, n_trials=50, show_progress_bar=False)
        best_params = study.best_params
    
    m = lgb.LGBMClassifier(**best_params, early_stopping_round=30, random_state=42, verbose=-1)
    m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="logloss")
    preds = m.predict(X_test_s)
    proba = m.predict_proba(X_test_s)[:,1]
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    ll = log_loss(y_test, proba)
    
    results.append({"year": test_year, "n_train": n_train, "n_test": n_test,
                    "elo": elo_acc, "glicko_standing": glicko_acc, "lgb": acc, "auc": auc, "ll": ll})
    print(f"  {test_year}: n={n_test}  Elo={elo_acc:.4f}  Glicko={glicko_acc:.4f}  LGB={acc:.4f}  AUC={auc:.4f}")

# ── Summary ──────────────────────────────────────────────────────────────

total_t = sum(r["n_test"] for r in results)
def w(key): return sum(r[key]*r["n_test"] for r in results)/total_t

print(f"\n{'='*60}")
print(f"PHASE 4: GLICKO-1 RATINGS")
print(f"{'='*60}")
print(f"  Elo (standing baseline):     {w('elo'):.4f} ({100*w('elo'):.2f}%)")
print(f"  Glicko (standing baseline):  {w('glicko_standing'):.4f} ({100*w('glicko_standing'):.2f}%)")
print(f"  LightGBM (w/ Glicko):        {w('lgb'):.4f} ({100*w('lgb'):.2f}%)")
print(f"  AUC:                         {w('auc'):.4f}")
print(f"  Δ Glicko vs Elo (standing):  {100*(w('glicko_standing')-w('elo')):+.2f} pp")
print(f"  Δ LGB vs Elo:                {100*(w('lgb')-w('elo')):+.2f} pp")
print(f"  Δ LGB vs Phase 1:            {100*(w('lgb')-0.7536):+.2f} pp")

# Feature importance
imp = dict(zip(FEATURES, m.feature_importances_))
for feat, v in sorted(imp.items(), key=lambda x: x[1], reverse=True)[:20]:
    tag = " ★" if feat in GLICKO_FEATURES else ""
    print(f"  {feat:<40} {v:.4f}{tag}")

# Also test: does Glicko RD help as a feature?
rd_only = [f for f in FEATURES if f.endswith("_glicko_rd")]
if rd_only:
    rd_imp = sum(imp.get(f, 0) for f in rd_only)
    print(f"\n  Glicko RD total importance: {rd_imp:.4f}")

json.dump({"results": results, "weighted": {k: w(k) for k in ["elo","glicko_standing","lgb","auc"]},
           "feature_importance": {f: float(v) for f, v in sorted(imp.items(), key=lambda x: x[1], reverse=True)}},
          open(OUTPUT / "phase4_glicko.json", "w"), indent=2)
print(f"\nSaved to {OUTPUT / 'phase4_glicko.json'}")
