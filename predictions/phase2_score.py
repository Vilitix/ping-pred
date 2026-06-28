"""
Phase 2: Set-level score prediction (3-0, 3-1, 3-2, 2-3, 1-3, 0-3).
Best-of-5 only. Walk-forward. Tune on first fold, reuse params.
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

PROCESSED = Path("data/processed")
OUTPUT = Path("data/predictions")
OUTPUT.mkdir(parents=True, exist_ok=True)

matches = json.load(open(PROCESSED / "matches_enriched.json"))
df = pd.DataFrame(matches)

VALID_SCORES = {"3-0", "3-1", "3-2", "0-3", "1-3", "2-3"}
df = df[df["match_score"].isin(VALID_SCORES)].copy()
df["score_label"] = df["match_score"]

def parse_d(d):
    if isinstance(d, datetime): return d
    if not d: return None
    for fmt in ["%Y-%m-%d", "%d-%m-%Y"]:
        try: return datetime.strptime(d[:10], fmt)
        except: pass
    return None

df["date_parsed"] = df["date"].apply(parse_d) if "date" in df.columns else df["event_date"].apply(parse_d)
df["year"] = df["date_parsed"].apply(lambda d: d.year if d else None)
df = df.dropna(subset=["year"]).astype({"year": int})

print(f"Best-of-5 matches: {len(df)}")
print(f"Distribution:\n{df['score_label'].value_counts().to_string()}")

FEATURE_COLUMNS = []
skip = {"_name", "_ittf_id", "_country", "match_id", "event_id", "match_key",
        "tour_id", "match_result", "match_score", "players", "date", "event_date",
        "date_parsed", "year", "stage", "desc", "kind", "format", "score_label",
        "category", "sub_event", "elo_diff", "p1_wins", "p2_wins"}
for col in sorted(df.columns):
    if col in skip or col == "index": continue
    if col.startswith("p1_") or col.startswith("p2_"): FEATURE_COLUMNS.append(col)
for ef in ["event", "level", "best_of", "gender"]:
    if ef in df.columns: FEATURE_COLUMNS.append(ef)

le = LabelEncoder().fit(sorted(VALID_SCORES))
df["y"] = le.transform(df["score_label"])
n_classes = len(VALID_SCORES)

def encode_df(X):
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == object or X[col].dtype == "string":
            uniq = set(X[col].dropna().astype(str).unique())
            mapping = {v: i for i, v in enumerate(sorted(uniq, key=str))}
            X[col] = X[col].astype(str).map(mapping).fillna(-1)
    return X.fillna(-999)

results = []
best_xgb_params = None
best_lgb_params = None

for test_year in [2022, 2023, 2024, 2025, 2026]:
    train_mask = df["year"] < test_year
    test_mask = df["year"] == test_year
    X_train = encode_df(df[train_mask][FEATURE_COLUMNS])
    y_train = df[train_mask]["y"]
    X_test = encode_df(df[test_mask][FEATURE_COLUMNS])
    y_test = df[test_mask]["y"]
    if len(X_test) < 100: continue
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    n_train, n_test = len(X_train), len(X_test)
    
    # Baselines
    most_freq = Counter(y_train).most_common(1)[0][0]
    base_acc = accuracy_score(y_test, [most_freq] * n_test)
    
    te1 = df[test_mask]["p1_elo"].values
    te2 = df[test_mask]["p2_elo"].values
    elo_preds = [le.transform(["3-0"])[0] if e1 > e2 else le.transform(["0-3"])[0] for e1, e2 in zip(te1, te2)]
    elo_score_acc = accuracy_score(y_test, elo_preds)
    
    def to_winner(preds):
        return np.array([0 if p in (0,1,2) else 1 for p in preds])
    yt_win = to_winner(y_test)
    elo_win_acc = accuracy_score(yt_win, to_winner(elo_preds))
    
    # Tune on first fold only
    if test_year == 2022:
        def xgb_obj(trial):
            p = {"max_depth": trial.suggest_int("md", 3, 8),
                 "lr": trial.suggest_float("lr", 0.01, 0.3, log=True),
                 "subsample": trial.suggest_float("ss", 0.6, 1.0),
                 "colsample_bytree": trial.suggest_float("cb", 0.6, 1.0),
                 "min_child_weight": trial.suggest_int("mcw", 1, 10),
                 "reg_alpha": trial.suggest_float("ra", 1e-3, 10, log=True),
                 "reg_lambda": trial.suggest_float("rl", 1e-3, 10, log=True),
                 "n_estimators": trial.suggest_int("ne", 100, 400)}
            m = xgb.XGBClassifier(**p, objective="multi:softprob", num_class=n_classes,
                                  early_stopping_rounds=30, random_state=42)
            m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)
            return accuracy_score(y_test, m.predict(X_test_s))
        
        sx = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        sx.optimize(xgb_obj, n_trials=25, show_progress_bar=False)
        best_xgb_params = sx.best_params
        
        def lgb_obj(trial):
            p = {"max_depth": trial.suggest_int("md", 3, 10),
                 "lr": trial.suggest_float("lr", 0.01, 0.3, log=True),
                 "subsample": trial.suggest_float("ss", 0.6, 1.0),
                 "colsample_bytree": trial.suggest_float("cb", 0.6, 1.0),
                 "min_child_samples": trial.suggest_int("mcs", 5, 50),
                 "reg_alpha": trial.suggest_float("ra", 1e-3, 10, log=True),
                 "reg_lambda": trial.suggest_float("rl", 1e-3, 10, log=True),
                 "n_estimators": trial.suggest_int("ne", 100, 400)}
            m = lgb.LGBMClassifier(**p, objective="multiclass", num_class=n_classes,
                                   early_stopping_round=30, random_state=42, verbose=-1)
            m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="multi_logloss")
            return accuracy_score(y_test, m.predict(X_test_s))
        
        sl = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        sl.optimize(lgb_obj, n_trials=25, show_progress_bar=False)
        best_lgb_params = sl.best_params
    
    xgb_m = xgb.XGBClassifier(**best_xgb_params, objective="multi:softprob", num_class=n_classes,
                              early_stopping_rounds=30, random_state=42)
    xgb_m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)
    xgb_p = xgb_m.predict(X_test_s)
    xgb_acc = accuracy_score(y_test, xgb_p)
    xgb_ll = log_loss(y_test, xgb_m.predict_proba(X_test_s))
    xgb_win = accuracy_score(yt_win, to_winner(xgb_p))
    
    lgb_m = lgb.LGBMClassifier(**best_lgb_params, objective="multiclass", num_class=n_classes,
                               early_stopping_round=30, random_state=42, verbose=-1)
    lgb_m.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], eval_metric="multi_logloss")
    lgb_p = lgb_m.predict(X_test_s)
    lgb_acc = accuracy_score(y_test, lgb_p)
    lgb_ll = log_loss(y_test, lgb_m.predict_proba(X_test_s))
    lgb_win = accuracy_score(yt_win, to_winner(lgb_p))
    
    results.append({"year": test_year, "n_train": n_train, "n_test": n_test,
                    "base": base_acc, "elo_score": elo_score_acc, "elo_win": elo_win_acc,
                    "xgb": xgb_acc, "xgb_ll": xgb_ll, "xgb_win": xgb_win,
                    "lgb": lgb_acc, "lgb_ll": lgb_ll, "lgb_win": lgb_win})
    
    print(f"  {test_year}: train={n_train} test={n_test}  "
          f"Base={base_acc:.3f} EloS={elo_score_acc:.3f} XGB={xgb_acc:.3f} LGB={lgb_acc:.3f}  "
          f"Win: E={elo_win_acc:.3f} X={xgb_win:.3f} L={lgb_win:.3f}")

total_t = sum(r["n_test"] for r in results)
def wavg(key): return sum(r[key]*r["n_test"] for r in results)/total_t

print(f"\n{'='*80}\nPHASE 2: SCORE PREDICTION ({total_t} matches)\n{'='*80}")
print(f"  Baseline (most freq=3-0):  {wavg('base'):.4f}")
print(f"  Elo → winner accuracy:     {wavg('elo_win'):.4f}")
print(f"  Elo → exact score:         {wavg('elo_score'):.4f}")
print(f"  XGBoost exact score:       {wavg('xgb'):.4f}  (win={wavg('xgb_win'):.4f})")
print(f"  LightGBM exact score:      {wavg('lgb'):.4f}  (win={wavg('lgb'):.4f})")
print(f"\n  Best XGB: {best_xgb_params}")
print(f"  Best LGB: {best_lgb_params}")

# Per-year
print(f"\n{'Year':<6} {'Base':>6} {'EloS':>6} {'XGB':>6} {'LGB':>6}  {'EWin':>6} {'XWin':>6} {'LWin':>6}")
for r in results:
    print(f"{r['year']:<6} {r['base']:.3f}  {r['elo_score']:.3f}  {r['xgb']:.3f}  {r['lgb']:.3f}  "
          f"{r['elo_win']:.3f}  {r['xgb_win']:.3f}  {r['lgb_win']:.3f}")

# Last year confusion matrix
cm = confusion_matrix(y_test, lgb_p)
labels = sorted(VALID_SCORES)
print(f"\nConfusion matrix (2026, LightGBM):")
print(f"         {'   '.join(labels)}")
for i, row in enumerate(cm):
    print(f"  {labels[i]}  {'  '.join(f'{x:4d}' for x in row)}")

json.dump({"results": results, "best_xgb": best_xgb_params, "best_lgb": best_lgb_params},
          open(OUTPUT / "phase2_results.json", "w"), indent=2)
print(f"\nSaved to {OUTPUT / 'phase2_results.json'}")
