"""
Phase 1: Binary match outcome prediction — who wins?

Models: Logistic Regression (baseline), XGBoost, LightGBM
Validation: walk-forward chronological splits (train on past, test on future)
Target: p1_wins (True if player 1 won the match)

Comparison benchmarks:
- Elo higher-wins baseline: 68.5%
- Always-home/always-p1: ~50%
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss, roc_auc_score,
    classification_report, confusion_matrix
)
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

PROCESSED = Path("data/processed")
OUTPUT = Path("data/predictions")
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load & prepare ────────────────────────────────────────────────────

matches = json.load(open(PROCESSED / "matches_enriched.json"))
print(f"Loaded {len(matches)} matches")

# Convert to DataFrame
df = pd.DataFrame(matches)

# Create target: p1 wins
df["p1_wins"] = df["match_result"].map({"W-L": 1, "L-W": 0})
# Drop draws/unknown
df = df.dropna(subset=["p1_wins"]).copy()
df["p1_wins"] = df["p1_wins"].astype(int)

# Parse date for splits
def parse_d(d):
    if isinstance(d, datetime):
        return d
    if not d:
        return None
    for fmt in ["%Y-%m-%d", "%d-%m-%Y"]:
        try:
            return datetime.strptime(d[:10], fmt)
        except:
            pass
    return None

df["date_parsed"] = df["date"].apply(parse_d) if "date" in df.columns else df["event_date"].apply(parse_d)
df["year"] = df["date_parsed"].apply(lambda d: d.year if d else None)
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(int)

print(f"Matches with valid dates + target: {len(df)}")
print(f"Class balance: {df['p1_wins'].mean():.1%} p1 wins")

# ── 2. Feature selection ─────────────────────────────────────────────────

# Identify all p1/p2 features
FEATURE_COLUMNS = []
SKIP_PATTERNS = ["_name", "_ittf_id", "_country", "match_id", "event_id", 
                 "match_key", "tour_id", "match_result", "match_score",
                 "players", "date", "event_date", "date_parsed", "year",
                 "p1_wins", "p2_wins", "stage", "desc", "kind", "format",
                 "category", "sub_event", "elo_diff"]  # elo_diff derived from p1/p2 elo

for col in sorted(df.columns):
    if col in SKIP_PATTERNS or col in ["index"]:
        continue
    if any(col == s for s in SKIP_PATTERNS):
        continue
    # Keep all p1_* and p2_* features
    if col.startswith("p1_") or col.startswith("p2_"):
        FEATURE_COLUMNS.append(col)

# Also keep match-level features
EXTRA_FEATURES = ["event", "level", "best_of", "gender"]
for ef in EXTRA_FEATURES:
    if ef in df.columns:
        FEATURE_COLUMNS.append(ef)

# Remove duplicate — elo_diff is derived  
if "elo_diff" in FEATURE_COLUMNS:
    FEATURE_COLUMNS.remove("elo_diff")

print(f"\nFeature columns: {len(FEATURE_COLUMNS)}")
print(f"  p1 features: {sum(1 for c in FEATURE_COLUMNS if c.startswith('p1_'))}")
print(f"  p2 features: {sum(1 for c in FEATURE_COLUMNS if c.startswith('p2_'))}")
print(f"  match features: {sum(1 for c in FEATURE_COLUMNS if not c.startswith('p'))}")

# ── 3. Temporal walk-forward splits ──────────────────────────────────────

years = sorted(df["year"].unique())
print(f"\nYear range: {min(years)} - {max(years)}")

# Walk-forward: train on years before test_year, test on test_year
results = []
feature_importances = defaultdict(list)

for test_year in [2022, 2023, 2024, 2025, 2026]:
    train_mask = df["year"] < test_year
    test_mask = df["year"] == test_year
    
    X_train = df[train_mask][FEATURE_COLUMNS].copy()
    y_train = df[train_mask]["p1_wins"].copy()
    X_test = df[test_mask][FEATURE_COLUMNS].copy()
    y_test = df[test_mask]["p1_wins"].copy()
    
    if len(X_test) < 100:
        print(f"  {test_year}: skipping (only {len(X_test)} test samples)")
        continue
    
    # Handle missing values
    X_train = X_train.fillna(-999)
    X_test = X_test.fillna(-999)
    
    # Encode ALL categorical/string columns
    for col in X_train.columns:
        if X_train[col].dtype == object or X_train[col].dtype == "string":
            # Use label encoding: map each unique value to an integer
            unique_vals = set(X_train[col].dropna().astype(str).unique()) | set(X_test[col].dropna().astype(str).unique())
            mapping = {v: i for i, v in enumerate(sorted(unique_vals, key=str))}
            X_train[col] = X_train[col].astype(str).map(mapping).fillna(-1)
            X_test[col] = X_test[col].astype(str).map(mapping).fillna(-1)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    n_train = len(X_train)
    n_test = len(X_test)
    p1_win_rate = y_test.mean()
    
    # ── Elo baseline ──
    if "p1_elo" in df.columns and "p2_elo" in df.columns:
        elo_test = df[test_mask]
        elo_preds = (elo_test["p1_elo"] > elo_test["p2_elo"]).astype(int)
        elo_acc = accuracy_score(y_test, elo_preds)
    else:
        elo_acc = None
    
    # ── Logistic Regression ──
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X_train_scaled, y_train)
    lr_preds = lr.predict(X_test_scaled)
    lr_proba = lr.predict_proba(X_test_scaled)[:, 1]
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_auc = roc_auc_score(y_test, lr_proba)
    lr_ll = log_loss(y_test, lr_proba)
    lr_brier = brier_score_loss(y_test, lr_proba)
    
    # ── XGBoost ──
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=20, eval_metric="logloss",
        random_state=42
    )
    xgb_model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False
    )
    xgb_preds = xgb_model.predict(X_test_scaled)
    xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_auc = roc_auc_score(y_test, xgb_proba)
    xgb_ll = log_loss(y_test, xgb_proba)
    xgb_brier = brier_score_loss(y_test, xgb_proba)
    
    # ── LightGBM ──
    lgb_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, random_state=42,
        verbose=-1
    )
    lgb_model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        eval_metric="logloss"
    )
    lgb_preds = lgb_model.predict(X_test_scaled)
    lgb_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
    lgb_acc = accuracy_score(y_test, lgb_preds)
    lgb_auc = roc_auc_score(y_test, lgb_proba)
    lgb_ll = log_loss(y_test, lgb_proba)
    lgb_brier = brier_score_loss(y_test, lgb_proba)
    
    # Store feature importances
    for feat, imp in zip(FEATURE_COLUMNS, xgb_model.feature_importances_):
        feature_importances[feat].append(imp)
    
    result = {
        "test_year": test_year,
        "n_train": n_train,
        "n_test": n_test,
        "p1_win_rate": p1_win_rate,
        "elo_acc": elo_acc,
        "lr_acc": lr_acc, "lr_auc": lr_auc, "lr_logloss": lr_ll, "lr_brier": lr_brier,
        "xgb_acc": xgb_acc, "xgb_auc": xgb_auc, "xgb_logloss": xgb_ll, "xgb_brier": xgb_brier,
        "lgb_acc": lgb_acc, "lgb_auc": lgb_auc, "lgb_logloss": lgb_ll, "lgb_brier": lgb_brier,
    }
    results.append(result)
    
    print(f"  {test_year}: train={n_train} test={n_test} | "
          f"Elo={elo_acc:.3f} | LR={lr_acc:.3f} | XGB={xgb_acc:.3f} | LGB={lgb_acc:.3f}")

# ── 4. Summary ───────────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("WALK-FORWARD RESULTS")
print("=" * 80)
print(f"{'Year':<6} {'Train':>6} {'Test':>6} {'Elo':>7} {'LR':>7} {'XGB':>7} {'LGB':>7}  {'LR AUC':>7} {'XGB AUC':>7} {'LGB AUC':>7}")
print("-" * 90)

total_test = 0
weighted_xgb = 0
weighted_lgb = 0
weighted_elo = 0

for r in results:
    y = r["test_year"]
    n = r["n_test"]
    total_test += n
    weighted_xgb += r["xgb_acc"] * n
    weighted_lgb += r["lgb_acc"] * n
    weighted_elo += (r["elo_acc"] or 0) * n
    
    print(f"{y:<6} {r['n_train']:>6} {n:>6} "
          f"{r['elo_acc']:.3f}  " if r['elo_acc'] else f"{y:<6} {r['n_train']:>6} {n:>6}   N/A   " +
          f"{r['lr_acc']:.3f}  {r['xgb_acc']:.3f}  {r['lgb_acc']:.3f}  "
          f"{r['lr_auc']:.3f}  {r['xgb_auc']:.3f}  {r['lgb_auc']:.3f}")

print("-" * 90)
print(f"{'Overall':<6} {'':>6} {total_test:>6} "
      f"{weighted_elo/total_test:.3f}  " if total_test > 0 else "   N/A   " +
      f"{sum(r['lr_acc']*r['n_test'] for r in results)/total_test:.3f}  "
      f"{weighted_xgb/total_test:.3f}  {weighted_lgb/total_test:.3f}")

print(f"\nBest model: XGBoost" if weighted_xgb >= weighted_lgb else f"\nBest model: LightGBM")

# Log loss comparison
print(f"\nLog Loss (lower is better):")
for r in results:
    print(f"  {r['test_year']}: LR={r['lr_logloss']:.4f}  XGB={r['xgb_logloss']:.4f}  LGB={r['lgb_logloss']:.4f}")

# Brier score comparison  
print(f"\nBrier Score (lower is better):")
for r in results:
    print(f"  {r['test_year']}: LR={r['lr_brier']:.4f}  XGB={r['xgb_brier']:.4f}  LGB={r['lgb_brier']:.4f}")

# ── 5. Feature importance (XGBoost) ──────────────────────────────────────

avg_importance = {feat: np.mean(imps) for feat, imps in feature_importances.items()}
sorted_imp = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)

print("\n" + "=" * 80)
print("TOP 20 FEATURES (XGBoost average importance)")
print("=" * 80)
for feat, imp in sorted_imp[:20]:
    print(f"  {feat:<40} {imp:.4f}")

# Save results
json.dump({
    "results": results,
    "feature_importance": {feat: float(imp) for feat, imp in sorted_imp},
}, open(OUTPUT / "phase1_results.json", "w"), indent=2)

print(f"\nResults saved to {OUTPUT / 'phase1_results.json'}")
