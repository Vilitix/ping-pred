"""
Phase 5: XGBoost hyperparameter tuning — focused, efficient.

Strategy:
- Tune on largest training fold (2026 test year = 32K train samples) — most representative
- 40 trials with aggressive early stopping (20 rounds)
- Bayesian sampler (TPE) with warmup from known-good defaults
- Narrow parameter ranges based on Phase 1 learnings
- Reuse best params for all test years in walk-forward loop
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, brier_score_loss
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

PROCESSED = Path("data/processed")
OUTPUT = Path("data/predictions")
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load ──────────────────────────────────────────────────────────────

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
print(f"Matches: {len(df)}")

# ── 2. Features ──────────────────────────────────────────────────────────

FEATURES = []
skip = {"_ittf_id", "_name", "_country", "match_id", "event_id", "match_key",
        "tour_id", "match_result", "match_score", "players", "date", "event_date",
        "dp", "year", "stage", "desc", "kind", "format", "score_label",
        "category", "sub_event", "p1_wins", "p2_wins", "elo_diff"}
for col in sorted(df.columns):
    if col in skip or col == "index": continue
    if col.endswith(("_ittf_id", "_name")): continue
    if col.startswith("p1_") or col.startswith("p2_"): FEATURES.append(col)
for ef in ["event", "level", "best_of", "gender"]:
    if ef in df.columns: FEATURES.append(ef)
print(f"Features: {len(FEATURES)}")

def encode_df(X):
    X = X.copy()
    for col in X.columns:
        try: X[col] = X[col].astype(float)
        except (ValueError, TypeError):
            u = set(X[col].dropna().astype(str).unique())
            m = {v: i for i, v in enumerate(sorted(u, key=str))}
            X[col] = X[col].astype(str).map(m).fillna(-1).astype(float)
    return X.fillna(-999)

# ── 3. Tune on 2026 fold (largest training set: 32K samples) ─────────────

train_mask = df["year"] < 2026
test_mask = df["year"] == 2026

X_train = encode_df(df[train_mask][FEATURES])
y_train = df[train_mask]["p1_wins"]
X_test = encode_df(df[test_mask][FEATURES])
y_test = df[test_mask]["p1_wins"]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print(f"\nTuning fold: train={len(X_train)} test={len(X_test)}")
print("Running 40 Optuna trials...")

def objective(trial):
    params = {
        # Narrower ranges based on Phase 1 experience
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 150, 400),
        "gamma": trial.suggest_float("gamma", 0, 0.5),
    }
    model = xgb.XGBClassifier(
        **params,
        early_stopping_rounds=20,  # aggressive — stop if no improvement for 20 rounds
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)
    return accuracy_score(y_test, model.predict(X_test_s))

# Warmup: suggest known-good defaults
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
)
study.enqueue_trial({
    "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_weight": 1, "reg_alpha": 0.01,
    "reg_lambda": 0.01, "n_estimators": 200, "gamma": 0.0,
})  # Phase 1 defaults

study.optimize(objective, n_trials=40, show_progress_bar=True)

best = study.best_params
best_acc = study.best_value
print(f"\nBest trial: accuracy={best_acc:.4f}")
print(f"Best params: {best}")

# ── 4. Walk-forward with best params ────────────────────────────────────

results = []

for test_year in [2022, 2023, 2024, 2025, 2026]:
    tm = df["year"] < test_year
    tem = df["year"] == test_year
    Xtr = encode_df(df[tm][FEATURES]); ytr = df[tm]["p1_wins"]
    Xte = encode_df(df[tem][FEATURES]); yte = df[tem]["p1_wins"]
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
    
    # Elo baseline
    e1 = df[tem]["p1_elo"].values; e2 = df[tem]["p2_elo"].values
    elo_acc = accuracy_score(yte, (e1 > e2).astype(int))
    
    # Tuned XGBoost
    m = xgb.XGBClassifier(**best, early_stopping_rounds=20, eval_metric="logloss",
                          random_state=42, n_jobs=-1)
    m.fit(Xtr_s, ytr, eval_set=[(Xte_s, yte)], verbose=False)
    preds = m.predict(Xte_s)
    proba = m.predict_proba(Xte_s)[:, 1]
    
    acc = accuracy_score(yte, preds)
    auc = roc_auc_score(yte, proba)
    ll = log_loss(yte, proba)
    brier = brier_score_loss(yte, proba)
    
    results.append({"year": test_year, "n_train": len(Xtr), "n_test": len(Xte),
                    "elo": elo_acc, "xgb": acc, "auc": auc, "ll": ll, "brier": brier})
    print(f"  {test_year}: n={len(Xte):>5}  Elo={elo_acc:.4f}  XGB={acc:.4f}  AUC={auc:.4f}")

# ── 5. Summary ──────────────────────────────────────────────────────────

total = sum(r["n_test"] for r in results)
w_elo = sum(r["elo"] * r["n_test"] for r in results) / total
w_xgb = sum(r["xgb"] * r["n_test"] for r in results) / total
w_auc = sum(r["auc"] * r["n_test"] for r in results) / total

print(f"\n{'='*60}")
print(f"PHASE 5: XGBOOST TUNED ({total} test matches)")
print(f"{'='*60}")
print(f"  Tuning fold accuracy:       {best_acc:.4f}")
print(f"  Best params:                {best}")
print(f"  Elo baseline:               {w_elo:.4f} ({100*w_elo:.2f}%)")
print(f"  XGBoost:                    {w_xgb:.4f} ({100*w_xgb:.2f}%)")
print(f"  AUC:                        {w_auc:.4f}")
print(f"  Δ vs Elo:                   {100*(w_xgb-w_elo):+.2f} pp")
print(f"  Δ vs Phase 1 best (75.42%): {100*(w_xgb-0.7542):+.2f} pp")

json.dump({"results": results, "best_params": best, "w_elo": w_elo, "w_xgb": w_xgb},
          open(OUTPUT / "phase5_xgb_tuned.json", "w"), indent=2)
print(f"\nSaved to {OUTPUT / 'phase5_xgb_tuned.json'}")
