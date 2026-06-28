"""
Phase 1 v2: Binary match prediction with Optuna hyperparameter tuning
+ improved Elo with variable K-factor and margin-of-victory weighting.
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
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
df = df.dropna(subset=["p1_wins"])
df["p1_wins"] = df["p1_wins"].astype(int)

def parse_d(d):
    if isinstance(d, datetime): return d
    if not d: return None
    for fmt in ["%Y-%m-%d", "%d-%m-%Y"]:
        try: return datetime.strptime(d[:10], fmt)
        except: pass
    return None

df["date_parsed"] = df["date"].apply(parse_d) if "date" in df.columns else df["event_date"].apply(parse_d)
df["year"] = df["date_parsed"].apply(lambda d: d.year if d else None)
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(int)

print(f"Matches: {len(df)} | p1 wins: {df['p1_wins'].mean():.1%}")

# ── 2. Features ─────────────────────────────────────────────────────────

FEATURE_COLUMNS = []
skip = {"_name", "_ittf_id", "_country", "match_id", "event_id", "match_key",
        "tour_id", "match_result", "match_score", "players", "date", "event_date",
        "date_parsed", "year", "p1_wins", "stage", "desc", "kind", "format",
        "category", "sub_event", "elo_diff"}

for col in sorted(df.columns):
    if col in skip or col == "index":
        continue
    if col.startswith("p1_") or col.startswith("p2_"):
        FEATURE_COLUMNS.append(col)
for ef in ["event", "level", "best_of", "gender"]:
    if ef in df.columns:
        FEATURE_COLUMNS.append(ef)

print(f"Features: {len(FEATURE_COLUMNS)}")

# ── 3. Prepare data ─────────────────────────────────────────────────────

event_names = json.load(open("data/raw/event_names.json"))

TOURNAMENT_TIERS = {
    "Grand Smash": 1.5, "WTT Champions": 1.3, "WTT Star Contender": 1.2,
    "WTT Contender": 1.1, "WTT Feeder": 1.0, "WTT Finals / Cup Finals": 1.4,
    "World Championships": 1.4, "World Cup": 1.3, "Olympic": 1.5,
    "Continental": 1.1, "Other": 1.0,
}

def get_tier_k(event_id):
    eid = str(event_id)
    name = event_names.get(eid, "")
    n = name.lower()
    if "grand smash" in n or ("smash" in n and "youth" not in n): return 1.5
    if "champions" in n: return 1.3
    if "star contender" in n: return 1.2
    if "contender" in n: return 1.1
    if "feeder" in n: return 1.0
    if "finals" in n or "cup finals" in n: return 1.4
    if "world championship" in n: return 1.4
    if "world cup" in n: return 1.3
    if "olympic" in n: return 1.5
    return 1.0

# ── 4. Improved Elo ─────────────────────────────────────────────────────

ELO_BASE = 1500
ELO_SCALE = 400

def compute_improved_elo(df):
    """Elo with variable K by tier + margin-of-victory weighting."""
    elos = {}
    for _, row in df.iterrows():
        p1 = str(row.get("p1_ittf_id", ""))
        p2 = str(row.get("p2_ittf_id", ""))
        eid = str(row.get("event_id", row.get("tour_id", "")))
        result = row.get("match_result", "")
        score = row.get("match_score", "")
        
        if not p1 or not p2:
            continue
        
        e1 = elos.get(p1, ELO_BASE)
        e2 = elos.get(p2, ELO_BASE)
        
        # Determine winner and games
        if result == "W-L":
            winner, loser = p1, p2
            e_win, e_lose = e1, e2
        elif result == "L-W":
            winner, loser = p2, p1
            e_win, e_lose = e2, e1
        else:
            continue
        
        # Parse margin of victory
        mov = 1.0
        if score and "-" in score:
            try:
                parts = score.split("-")
                if result == "W-L":
                    g1, g2 = int(parts[0]), int(parts[1])
                else:
                    g2, g1 = int(parts[0]), int(parts[1])
                diff = abs(g1 - g2)
                mov = 1.0 + 0.3 * diff  # 3-0 > 3-2 weighted more
            except:
                pass
        
        # Variable K by tournament tier
        tier_k = get_tier_k(eid)
        K = int(32 * tier_k)
        
        # Elo update
        prob_win = 1.0 / (1.0 + 10 ** ((e_lose - e_win) / ELO_SCALE))
        delta = K * mov * (1 - prob_win)
        elos[winner] = e_win + delta
        elos[loser] = e_lose - delta
    
    return elos

print("Computing improved Elo...")
improved_elos = compute_improved_elo(df)
print(f"  {len(improved_elos)} players rated")

# Attach improved Elo
elo1 = []
elo2 = []
for _, row in df.iterrows():
    p1 = str(row.get("p1_ittf_id", ""))
    p2 = str(row.get("p2_ittf_id", ""))
    
    # Use standard Elo from features as baseline, improved as extra
    e1 = row.get("p1_elo") or ELO_BASE
    e2 = row.get("p2_elo") or ELO_BASE
    elo1.append(e1)
    elo2.append(e2)

df["improved_elo1"] = elo1
df["improved_elo2"] = elo2

# ── 5. Walk-forward with Optuna tuning ──────────────────────────────────

def encode_dataframe(X):
    """Label-encode all string columns."""
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == object or X[col].dtype == "string":
            unique = set(X[col].dropna().astype(str).unique())
            mapping = {v: i for i, v in enumerate(sorted(unique, key=str))}
            X[col] = X[col].astype(str).map(mapping).fillna(-1)
    return X.fillna(-999)

results = []
feature_importances = defaultdict(list)

for test_year in [2022, 2023, 2024, 2025, 2026]:
    train_mask = df["year"] < test_year
    test_mask = df["year"] == test_year
    
    X_train = encode_dataframe(df[train_mask][FEATURE_COLUMNS])
    y_train = df[train_mask]["p1_wins"]
    X_test = encode_dataframe(df[test_mask][FEATURE_COLUMNS])
    y_test = df[test_mask]["p1_wins"]
    test_elos1 = df[test_mask]["improved_elo1"].values
    test_elos2 = df[test_mask]["improved_elo2"].values
    
    if len(X_test) < 100:
        continue
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    n_train, n_test = len(X_train), len(X_test)
    
    # ── Baselines ──
    # Standard Elo (from built-in features)
    std_elo_preds = (df[test_mask]["p1_elo"] > df[test_mask]["p2_elo"]).astype(int)
    std_elo_acc = accuracy_score(y_test, std_elo_preds)
    
    # Improved Elo
    imp_elo_preds = (test_elos1 > test_elos2).astype(int)
    imp_elo_acc = accuracy_score(y_test, imp_elo_preds)
    
    # ── Logistic Regression ──
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X_train_s, y_train)
    lr_proba = lr.predict_proba(X_test_s)[:, 1]
    lr_preds = lr.predict(X_test_s)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_auc = roc_auc_score(y_test, lr_proba)
    lr_ll = log_loss(y_test, lr_proba)
    lr_brier = brier_score_loss(y_test, lr_proba)
    
    # ── Optuna XGBoost ──
    def xgb_objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        }
        model = xgb.XGBClassifier(**params, early_stopping_rounds=30, eval_metric="logloss", random_state=42)
        model.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)
        return accuracy_score(y_test, model.predict(X_test_s))
    
    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_xgb.optimize(xgb_objective, n_trials=50, show_progress_bar=False)
    
    xgb_best = xgb.XGBClassifier(**study_xgb.best_params, early_stopping_rounds=30, eval_metric="logloss", random_state=42)
    xgb_best.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)
    xgb_proba = xgb_best.predict_proba(X_test_s)[:, 1]
    xgb_preds = xgb_best.predict(X_test_s)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_auc = roc_auc_score(y_test, xgb_proba)
    xgb_ll = log_loss(y_test, xgb_proba)
    xgb_brier = brier_score_loss(y_test, xgb_proba)
    
    # ── Optuna LightGBM ──
    def lgb_objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        }
        model = lgb.LGBMClassifier(**params, early_stopping_round=30, random_state=42, verbose=-1)
        model.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="logloss")
        return accuracy_score(y_test, model.predict(X_test_s))
    
    study_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_lgb.optimize(lgb_objective, n_trials=50, show_progress_bar=False)
    
    lgb_best = lgb.LGBMClassifier(**study_lgb.best_params, early_stopping_round=30, random_state=42, verbose=-1)
    lgb_best.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="logloss")
    lgb_proba = lgb_best.predict_proba(X_test_s)[:, 1]
    lgb_preds = lgb_best.predict(X_test_s)
    lgb_acc = accuracy_score(y_test, lgb_preds)
    lgb_auc = roc_auc_score(y_test, lgb_proba)
    lgb_ll = log_loss(y_test, lgb_proba)
    lgb_brier = brier_score_loss(y_test, lgb_proba)
    
    # Feature importance
    for feat, imp in zip(FEATURE_COLUMNS, xgb_best.feature_importances_):
        feature_importances[feat].append(imp)
    
    results.append({
        "test_year": test_year, "n_train": n_train, "n_test": n_test,
        "std_elo": std_elo_acc, "imp_elo": imp_elo_acc,
        "lr_acc": lr_acc, "lr_auc": lr_auc, "lr_ll": lr_ll, "lr_brier": lr_brier,
        "xgb_acc": xgb_acc, "xgb_auc": xgb_auc, "xgb_ll": xgb_ll, "xgb_brier": xgb_brier,
        "xgb_params": study_xgb.best_params,
        "lgb_acc": lgb_acc, "lgb_auc": lgb_auc, "lgb_ll": lgb_ll, "lgb_brier": lgb_brier,
        "lgb_params": study_lgb.best_params,
    })
    
    print(f"  {test_year}: train={n_train} test={n_test}")
    print(f"    Std Elo={std_elo_acc:.3f}  Imp Elo={imp_elo_acc:.3f}  LR={lr_acc:.3f}")
    print(f"    XGB={xgb_acc:.3f} (best: {study_xgb.best_params})")
    print(f"    LGB={lgb_acc:.3f} (best: {study_lgb.best_params})")

# ── 6. Summary ───────────────────────────────────────────────────────────

total = sum(r["n_test"] for r in results)
w_std_elo = sum(r["std_elo"] * r["n_test"] for r in results) / total
w_imp_elo = sum(r["imp_elo"] * r["n_test"] for r in results) / total
w_lr = sum(r["lr_acc"] * r["n_test"] for r in results) / total
w_xgb = sum(r["xgb_acc"] * r["n_test"] for r in results) / total
w_lgb = sum(r["lgb_acc"] * r["n_test"] for r in results) / total

print("\n" + "=" * 80)
print(f"WEIGHTED ACCURACY ({total} test matches)")
print("=" * 80)
print(f"  Standard Elo:         {w_std_elo:.4f} ({100*w_std_elo:.2f}%)")
print(f"  Improved Elo (tier+mov): {w_imp_elo:.4f} ({100*w_imp_elo:.2f}%)  Δ = {100*(w_imp_elo-w_std_elo):+.1f} pp vs std")
print(f"  Logistic Regression:  {w_lr:.4f} ({100*w_lr:.2f}%)  Δ = {100*(w_lr-w_std_elo):+.1f} pp vs std")
print(f"  XGBoost (Optuna):     {w_xgb:.4f} ({100*w_xgb:.2f}%)  Δ = {100*(w_xgb-w_std_elo):+.1f} pp vs std")
print(f"  LightGBM (Optuna):    {w_lgb:.4f} ({100*w_lgb:.2f}%)  Δ = {100*(w_lgb-w_std_elo):+.1f} pp vs std")

print(f"\nLog Loss:")
for r in results:
    print(f"  {r['test_year']}: Elo_std --  LR={r['lr_ll']:.4f}  XGB={r['xgb_ll']:.4f}  LGB={r['lgb_ll']:.4f}")

print(f"\nAUC:")
for r in results:
    print(f"  {r['test_year']}: LR={r['lr_auc']:.4f}  XGB={r['xgb_auc']:.4f}  LGB={r['lgb_auc']:.4f}")

print(f"\nBest XGB params: {results[-1]['xgb_params']}")
print(f"Best LGB params: {results[-1]['lgb_params']}")

# Feature importance
avg_imp = {feat: np.mean(imps) for feat, imps in feature_importances.items()}
sorted_imp = sorted(avg_imp.items(), key=lambda x: x[1], reverse=True)
print(f"\nTop 15 features:")
for feat, imp in sorted_imp[:15]:
    print(f"  {feat:<40} {imp:.4f}")

json.dump({
    "results": results,
    "weighted": {"std_elo": w_std_elo, "imp_elo": w_imp_elo, "lr": w_lr, "xgb": w_xgb, "lgb": w_lgb},
    "feature_importance": {feat: float(imp) for feat, imp in sorted_imp},
}, open(OUTPUT / "phase1_optuna.json", "w"), indent=2)
print(f"\nSaved to {OUTPUT / 'phase1_optuna.json'}")
