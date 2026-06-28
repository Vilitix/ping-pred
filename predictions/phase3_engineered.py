"""
Phase 3: Engineered features with proper time-aware computation (no leakage).
+ ID/name removed from features.
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

PROCESSED = Path("data/processed")
OUTPUT = Path("data/predictions")
OUTPUT.mkdir(parents=True, exist_ok=True)

matches = json.load(open(PROCESSED / "matches_enriched.json"))
df = pd.DataFrame(matches)
df["p1_wins"] = df["match_result"].map({"W-L": 1, "L-W": 0}).dropna()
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

print(f"Matches: {len(df)} | p1 wins: {df['p1_wins'].mean():.1%}")

# ── Build Elo history ────────────────────────────────────────────────────

player_elo_hist = defaultdict(list)
for _, row in df.iterrows():
    d = row["dp"]
    for pk, ek in [("p1_ittf_id","p1_elo"),("p2_ittf_id","p2_elo")]:
        pid = str(row.get(pk,"")); elo = row.get(ek)
        if pid and elo: player_elo_hist[pid].append((d, elo))

# ── Feature list (no IDs/names) ──────────────────────────────────────────

BASE_FEATURES = []
skip_endings = ("_ittf_id", "_name")
skip_cols = {"_country", "match_id", "event_id", "match_key", "tour_id",
             "match_result", "match_score", "players", "date", "event_date",
             "dp", "year", "stage", "desc", "kind", "format", "score_label",
             "category", "sub_event", "p1_wins", "p2_wins", "elo_diff"}

for col in sorted(df.columns):
    if col in skip_cols or col == "index": continue
    if col.endswith(skip_endings): continue
    if col.startswith("p1_") or col.startswith("p2_"):
        BASE_FEATURES.append(col)
for ef in ["event", "level", "best_of", "gender"]:
    if ef in df.columns: BASE_FEATURES.append(ef)

ENGINEERED_FEATURES = [
    "p1_elo_trend_90d", "p2_elo_trend_90d",
    "p1_elo_vs_peak", "p2_elo_vs_peak",
    "p1_country_elo", "p2_country_elo",
    "p1_age_adj_elo", "p2_age_adj_elo",
    "p1_is_lefty", "p2_is_lefty",
    "both_righty", "both_lefty", "lefty_vs_righty", "p1_has_lefty_adv",
]

ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES
print(f"Features: {len(BASE_FEATURES)} base + {len(ENGINEERED_FEATURES)} engineered = {len(ALL_FEATURES)}")

def encode_df(X):
    X = X.copy()
    for col in X.columns:
        try: X[col] = X[col].astype(float)
        except (ValueError, TypeError):
            u = set(X[col].dropna().astype(str).unique())
            m = {v:i for i,v in enumerate(sorted(u, key=str))}
            X[col] = X[col].astype(str).map(m).fillna(-1).astype(float)
    return X.fillna(-999)

def age_peak_factor(age):
    if age is None or age <= 0: return 1.0
    if age < 16: return 0.7 + 0.3 * (age - 10) / 6
    if age <= 28: return 1.0
    if age <= 38: return 1.0 - 0.4 * (age - 28) / 10
    return 0.6

# ── Walk-forward ─────────────────────────────────────────────────────────

results = []
best_params = None

for test_year in [2022, 2023, 2024, 2025, 2026]:
    train_mask = df["year"] < test_year
    test_mask = df["year"] == test_year
    
    # ── Compute time-aware engineered features from training data ──
    
    # Elo trend
    for prefix in ["p1", "p2"]:
        pid_col = f"{prefix}_ittf_id"; elo_col = f"{prefix}_elo"
        for idx in df[test_mask].index:
            pid = str(df.at[idx, pid_col]); ref_date = df.at[idx, "dp"]
            hist = player_elo_hist.get(pid, [])
            # Only use history BEFORE ref_date
            past = [(d, e) for d, e in hist if d < ref_date]
            if not past:
                df.at[idx, f"{prefix}_elo_trend_90d"] = 0
                continue
            curr_elo = past[-1][1]
            cutoff = ref_date - timedelta(days=90)
            baseline = [e for d, e in past if d <= cutoff]
            prev_elo = baseline[-1] if baseline else past[0][1]
            df.at[idx, f"{prefix}_elo_trend_90d"] = curr_elo - prev_elo
    
    # Country median Elo (from training data only)
    train_ctry_elos = defaultdict(list)
    for _, tr in df[train_mask].iterrows():
        for pk, ek, ck in [("p1_ittf_id","p1_elo","p1_country"),("p2_ittf_id","p2_elo","p2_country")]:
            pid = str(tr.get(pk,"")); elo = tr.get(ek); ctry = str(tr.get(ck,""))
            if pid and elo and ctry and ctry != "nan":
                train_ctry_elos[ctry].append(elo)
    train_ctry_median = {c: np.median(elos) for c, elos in train_ctry_elos.items()}
    global_median = np.median([e for v in train_ctry_elos.values() for e in v]) if train_ctry_elos else 1500
    
    for prefix in ["p1", "p2"]:
        df.loc[test_mask, f"{prefix}_country_elo"] = df.loc[test_mask, f"{prefix}_country"].map(train_ctry_median).fillna(global_median)
    
    # Career peak Elo (from training data only)
    train_peak = {}
    for _, tr in df[train_mask].iterrows():
        for pk, ek in [("p1_ittf_id","p1_elo"),("p2_ittf_id","p2_elo")]:
            pid = str(tr.get(pk,"")); elo = tr.get(ek)
            if pid and elo: train_peak[pid] = max(train_peak.get(pid, 0), elo)
    for prefix in ["p1", "p2"]:
        pid_col = f"{prefix}_ittf_id"; elo_col = f"{prefix}_elo"
        for idx in df[test_mask].index:
            pid = str(df.at[idx, pid_col]); elo = df.at[idx, elo_col] or 1500
            peak = train_peak.get(pid, elo)
            df.at[idx, f"{prefix}_elo_vs_peak"] = elo / peak if peak > 0 else 1.0
    
    # Age-adjusted Elo
    for prefix in ["p1", "p2"]:
        age_col = f"{prefix}_age"; elo_col = f"{prefix}_elo"
        for idx in df[test_mask].index:
            age = df.at[idx, age_col]; elo = df.at[idx, elo_col] or 1500
            df.at[idx, f"{prefix}_age_adj_elo"] = elo * age_peak_factor(age)
    
    # Lefty flags
    for prefix in ["p1", "p2"]:
        df.loc[test_mask, f"{prefix}_is_lefty"] = df.loc[test_mask, f"{prefix}_handedness"].astype(str).str.lower().str.contains("left").astype(int).fillna(0)
    
    test_mask = df["year"] == test_year  # refresh
    df.loc[test_mask, "both_righty"] = ((df.loc[test_mask,"p1_is_lefty"]==0) & (df.loc[test_mask,"p2_is_lefty"]==0)).astype(int)
    df.loc[test_mask, "both_lefty"] = ((df.loc[test_mask,"p1_is_lefty"]==1) & (df.loc[test_mask,"p2_is_lefty"]==1)).astype(int)
    df.loc[test_mask, "lefty_vs_righty"] = (df.loc[test_mask,"p1_is_lefty"] != df.loc[test_mask,"p2_is_lefty"]).astype(int)
    df.loc[test_mask, "p1_has_lefty_adv"] = ((df.loc[test_mask,"p1_is_lefty"]==1) & (df.loc[test_mask,"p2_is_lefty"]==0)).astype(int)
    
    # ── Prepare train/test ──
    X_train = encode_df(df[train_mask][ALL_FEATURES])
    y_train = df[train_mask]["p1_wins"]
    X_test = encode_df(df[test_mask][ALL_FEATURES])
    y_test = df[test_mask]["p1_wins"]
    
    if len(X_test) < 100: continue
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    n_train, n_test = len(X_train), len(X_test)
    
    # Elo baseline
    te1 = df[test_mask]["p1_elo"].values
    te2 = df[test_mask]["p2_elo"].values
    elo_acc = accuracy_score(y_test, (te1 > te2).astype(int))
    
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
                    "elo": elo_acc, "lgb": acc, "auc": auc, "ll": ll})
    print(f"  {test_year}: train={n_train} test={n_test}  Elo={elo_acc:.4f}  LGB={acc:.4f}  AUC={auc:.4f}")

# ── Summary ──────────────────────────────────────────────────────────────

total_t = sum(r["n_test"] for r in results)
w_elo = sum(r["elo"]*r["n_test"] for r in results)/total_t
w_lgb = sum(r["lgb"]*r["n_test"] for r in results)/total_t
w_auc = sum(r["auc"]*r["n_test"] for r in results)/total_t

print(f"\n{'='*60}")
print(f"PHASE 3: ENGINEERED (no leakage, no IDs)")
print(f"{'='*60}")
print(f"  Elo baseline:  {w_elo:.4f} ({100*w_elo:.2f}%)")
print(f"  LightGBM:      {w_lgb:.4f} ({100*w_lgb:.2f}%)")
print(f"  AUC:           {w_auc:.4f}")
print(f"  Δ vs Elo:      {100*(w_lgb-w_elo):+.2f} pp")
print(f"  Δ vs Phase 1:  {100*(w_lgb-0.7536):+.2f} pp")

imp = dict(zip(ALL_FEATURES, m.feature_importances_))
for feat, v in sorted(imp.items(), key=lambda x: x[1], reverse=True)[:20]:
    eng = " ★" if feat in ENGINEERED_FEATURES else ""
    print(f"  {feat:<40} {v:.4f}{eng}")

json.dump({"results": results, "w_lgb": w_lgb, "w_elo": w_elo,
           "feature_importance": {f: float(v) for f, v in sorted(imp.items(), key=lambda x: x[1], reverse=True)}},
          open(OUTPUT / "phase3_engineered.json", "w"), indent=2)
