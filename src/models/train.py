from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FIB = [1, 2, 3, 5, 8, 13]
NUM_COLS = ["title_len", "desc_len", "text_words", "has_description"]
TEXT_COL = "text"
CAT_COLS = ["project"]
FIB_POS = {sp: i for i, sp in enumerate(FIB)}


def acc_pm1(y_true, y_pred) -> float:
    t = np.array([FIB_POS[v] for v in y_true])
    p = np.array([FIB_POS[v] for v in y_pred])
    return float(np.mean(np.abs(t - p) <= 1))


def metric_row(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "mae": round(mean_absolute_error(y_true, y_pred), 4),
        "acc_pm1": round(acc_pm1(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
    }


def make_preprocessor(max_features: int = 20000) -> ColumnTransformer:
    return ColumnTransformer([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                  min_df=3, sublinear_tf=True), TEXT_COL),
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def cv_metrics(pipe, X, y, cv) -> dict:
    pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)
    return metric_row(y, pred)


def tune_lgbm(X, y, n_trials: int, seed: int = 42) -> dict:
    import lightgbm as lgb
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    idx = np.random.RandomState(seed).choice(len(X), size=min(8000, len(X)), replace=False)
    Xs, ys = X.iloc[idx], y.iloc[idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        pipe = Pipeline([
            ("prep", make_preprocessor()),
            ("clf", lgb.LGBMClassifier(class_weight="balanced", random_state=seed,
                                       n_jobs=-1, verbose=-1, **params)),
        ])
        pred = cross_val_predict(pipe, Xs, ys, cv=cv, n_jobs=1)
        return f1_score(ys, pred, average="macro")

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    history = [{"trial": t.number, "value": round(t.value, 4), **t.params}
               for t in study.trials]
    return {"best_params": study.best_params, "best_value": round(study.best_value, 4),
            "history": history}


def tune_logreg(X, y, n_trials: int, seed: int = 42) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    idx = np.random.RandomState(seed).choice(len(X), size=min(8000, len(X)), replace=False)
    Xs, ys = X.iloc[idx], y.iloc[idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", 0.01, 100.0, log=True),
            "max_features": trial.suggest_int("max_features", 20000, 60000, step=10000),
        }
        pipe = Pipeline([
            ("prep", make_preprocessor(max_features=params["max_features"])),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       C=params["C"])),
        ])
        pred = cross_val_predict(pipe, Xs, ys, cv=cv, n_jobs=1)
        return f1_score(ys, pred, average="macro")

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    history = [{"trial": t.number, "value": round(t.value, 4), **t.params}
               for t in study.trials]
    return {"best_params": study.best_params, "best_value": round(study.best_value, 4),
            "history": history}


def make_logreg(params: dict) -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor(max_features=params.get("max_features", 20000))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   C=params.get("C", 1.0))),
    ])


def make_lgbm(params: dict) -> Pipeline:
    import lightgbm as lgb
    return Pipeline([
        ("prep", make_preprocessor()),
        ("clf", lgb.LGBMClassifier(class_weight="balanced", random_state=42,
                                   n_jobs=-1, verbose=-1, **params)),
    ])


def lopo_eval(X, y, projects, builder) -> list[dict]:
    rows = []
    for proj in sorted(projects.unique()):
        tr = projects != proj
        te = ~tr
        if te.sum() < 50:
            continue
        pipe = builder()
        pipe.fit(X[tr], y[tr])
        m = metric_row(y[te], pipe.predict(X[te]))
        rows.append({"project": proj, "n_test": int(te.sum()), **m})
    return rows


def regularization_path(X_tr, y_tr, X_te, y_te, grid=(0.1, 0.3, 1.0, 3.0)) -> list[dict]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rows = []
    for C in grid:
        pipe = make_logreg({"C": C, "max_features": 40000})
        pred_cv = cross_val_predict(pipe, X_tr, y_tr, cv=cv, n_jobs=1)
        pipe.fit(X_tr, y_tr)
        rows.append({
            "C": C,
            "cv_f1_macro": round(f1_score(y_tr, pred_cv, average="macro"), 4),
            "train": metric_row(y_tr, pipe.predict(X_tr)),
            "test": metric_row(y_te, pipe.predict(X_te)),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--skip-lopo", action="store_true")
    ap.add_argument("--skip-external", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    df = pd.read_csv("data/processed/issues_clean.csv")
    X = df[[TEXT_COL, *NUM_COLS, *CAT_COLS]]
    y = df["sp_fib"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    import lightgbm as lgb

    print("[1/5] baseline: TF-IDF + LogisticRegression")
    baseline = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
    ])
    res = {"logreg_baseline": {"cv": cv_metrics(baseline, X_tr, y_tr, cv)}}
    baseline.fit(X_tr, y_tr)
    res["logreg_baseline"]["train"] = metric_row(y_tr, baseline.predict(X_tr))
    res["logreg_baseline"]["test"] = metric_row(y_te, baseline.predict(X_te))
    print("  ", res["logreg_baseline"])

    print("[2/5] RandomForest")
    rf = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                       class_weight="balanced_subsample",
                                       random_state=42, n_jobs=-1)),
    ])
    res["random_forest"] = {"cv": cv_metrics(rf, X_tr, y_tr, cv)}
    rf.fit(X_tr, y_tr)
    res["random_forest"]["train"] = metric_row(y_tr, rf.predict(X_tr))
    res["random_forest"]["test"] = metric_row(y_te, rf.predict(X_te))
    print("  ", res["random_forest"])

    print(f"[3/5] LightGBM + Optuna ({args.trials} trials)")
    tune = tune_lgbm(X_tr, y_tr, args.trials)
    lgbm = make_lgbm(tune["best_params"])
    res["lightgbm"] = {"cv": cv_metrics(lgbm, X_tr, y_tr, cv)}
    lgbm.fit(X_tr, y_tr)
    res["lightgbm"]["train"] = metric_row(y_tr, lgbm.predict(X_tr))
    res["lightgbm"]["test"] = metric_row(y_te, lgbm.predict(X_te))
    res["lightgbm"]["optuna"] = tune
    print("  ", res["lightgbm"]["cv"], res["lightgbm"]["train"], res["lightgbm"]["test"])

    print(f"[4/5] LogReg + Optuna ({args.trials} trials)")
    tune_lr = tune_logreg(X_tr, y_tr, args.trials)
    lr_t = make_logreg(tune_lr["best_params"])
    res["logreg_tuned"] = {"cv": cv_metrics(lr_t, X_tr, y_tr, cv)}
    lr_t.fit(X_tr, y_tr)
    res["logreg_tuned"]["train"] = metric_row(y_tr, lr_t.predict(X_tr))
    res["logreg_tuned"]["test"] = metric_row(y_te, lr_t.predict(X_te))
    res["logreg_tuned"]["optuna"] = tune_lr
    print("  ", res["logreg_tuned"]["cv"], res["logreg_tuned"]["train"], res["logreg_tuned"]["test"])


    print("[5/5] финальная модель: выбор лучшей, путь регуляризации, gap")
    builders = {
        "logreg_baseline": lambda: make_logreg({}),
        "random_forest": lambda: Pipeline([
            ("prep", make_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                           class_weight="balanced_subsample",
                                           random_state=42, n_jobs=-1)),
        ]),
        "lightgbm": lambda: make_lgbm(tune["best_params"]),
        "logreg_tuned": lambda: make_logreg(tune_lr["best_params"]),
    }
    best_name = max(builders, key=lambda k: res[k]["cv"]["f1_macro"])
    best_params = {"lightgbm": tune["best_params"],
                   "logreg_tuned": tune_lr["best_params"]}.get(best_name, {})
    print("   лучшая по CV F1-macro:", best_name)

    c_path = []
    if best_name.startswith("logreg"):
        c_path = regularization_path(X_tr, y_tr, X_te, y_te)
        best_cv = max(r["cv_f1_macro"] for r in c_path)
        best_row = min((r for r in c_path if r["cv_f1_macro"] >= best_cv - 0.002),
                       key=lambda r: r["C"])
        best_params = {"C": best_row["C"], "max_features": 40000}
        print(f"   путь регуляризации -> C={best_row['C']}")

    final = make_logreg(best_params) if best_name.startswith("logreg") \
        else builders[best_name]()
    final.fit(X_tr, y_tr)

    pred_tr = final.predict(X_tr)
    pred_te = final.predict(X_te)
    gap = {"train": metric_row(y_tr, pred_tr), "test": metric_row(y_te, pred_te)}

    final_builder = (lambda: make_logreg(best_params)) \
        if best_name.startswith("logreg") else builders[best_name]

    curve = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        n = int(len(X_tr) * frac)
        p = final_builder()
        p.fit(X_tr.iloc[:n], y_tr.iloc[:n])
        curve.append({"train_size": n,
                      **metric_row(y_te, p.predict(X_te))})

    per_class = {}
    for sp in FIB:
        mask = (y_te == sp)
        per_class[str(sp)] = {
            "n": int(mask.sum()),
            "recall": round(float((pred_te[mask.to_numpy()] == sp).mean()), 4),
        }
    cm = confusion_matrix(y_te, pred_te, labels=FIB).tolist()

    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": [TEXT_COL, *NUM_COLS, *CAT_COLS]},
                "models/model.joblib")

    report = {
        "data": {"n_total": int(len(df)), "n_train": int(len(X_tr)),
                 "n_test": int(len(X_te)),
                 "class_balance": y.value_counts().sort_index().to_dict()},
        "models": res,
        "final": {"name": best_name, "params": best_params,
                  "gap": gap, "learning_curve": curve, "c_path": c_path,
                  "per_class_recall": per_class, "confusion_matrix": cm},
    }

    if not args.skip_lopo:
        print("[6/6] leave-one-project-out")
        report["lopo"] = lopo_eval(X, y, df["project"],
                                   lambda: make_logreg(best_params))
    else:
        report["lopo"] = []

    if not args.skip_external:
        ext_path = Path("data/processed/external_clean.csv")
        if ext_path.exists():
            ext = pd.read_csv(ext_path)
            X_ext = ext[[TEXT_COL, *NUM_COLS, *CAT_COLS]]
            y_ext = ext["sp_fib"]
            report["external"] = {
                "n": int(len(ext)),
                "projects": sorted(ext["project"].unique().tolist()),
                **metric_row(y_ext, final.predict(X_ext)),
            }

    report["elapsed_sec"] = round(time.time() - t_start, 1)
    with open("models/metrics.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"готово за {report['elapsed_sec']} c -> models/metrics.json")


if __name__ == "__main__":
    main()
