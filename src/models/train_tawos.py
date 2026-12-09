from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.train import (CAT_COLS, NUM_COLS, TEXT_COL, make_logreg,
                              metric_row)

PROCESSED = Path("data/processed")
OUT = Path("models/metrics_tawos.json")

PROJECT_CANON = {
    "appceleratorstudio": "tistud", "aptanastudio": "apstud",
    "bamboo": "bam", "clover": "clov", "datamanagement": "dm",
    "duracloud": "duracloud", "mesos": "mesos", "moodle": "mdl",
    "mule": "mule", "springxd": "xd", "titanium": "timob",
    "usergrid": "usergrid",
}


def normalize_projects(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    p = df["project"].astype(str).str.lower()
    df["project"] = p.map(lambda x: PROJECT_CANON.get(x, x))
    return df


def fit_eval(train_X, train_y, test_X, test_y) -> dict:
    pipe = make_logreg({"C": 1.0, "max_features": 40000})
    pipe.fit(train_X, train_y)
    return {
        "train": metric_row(train_y, pipe.predict(train_X)),
        "test": metric_row(test_y, pipe.predict(test_X)),
        "pipe": pipe,
    }


def scenario_split(df: pd.DataFrame, name: str, res: dict) -> None:
    X = df[[TEXT_COL, *NUM_COLS, *CAT_COLS]]
    y = df["sp_fib"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    r = fit_eval(X_tr, y_tr, X_te, y_te)
    entry = {"n_train": len(X_tr), "n_test": len(X_te),
             "train": r["train"], "test": r["test"],
             "gap_f1": round(r["train"]["f1_macro"] - r["test"]["f1_macro"], 4)}
    if "source" in df.columns:
        src_te = df.loc[X_te.index, "source"]
        pred = r["pipe"].predict(X_te)
        entry["test_by_source"] = {
            s: metric_row(y_te[src_te == s], pred[src_te == s])
            for s in sorted(src_te.unique())
        }
    res[name] = entry
    print(name, entry["test"], "gap:", entry["gap_f1"], flush=True)


def scenario_transfer(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      name: str, res: dict) -> None:
    X_tr = train_df[[TEXT_COL, *NUM_COLS, *CAT_COLS]]
    y_tr = train_df["sp_fib"]
    X_te = test_df[[TEXT_COL, *NUM_COLS, *CAT_COLS]]
    y_te = test_df["sp_fib"]
    r = fit_eval(X_tr, y_tr, X_te, y_te)
    res[name] = {"n_train": len(X_tr), "n_test": len(X_te),
                 "train": r["train"], "test": r["test"],
                 "gap_f1": round(r["train"]["f1_macro"] - r["test"]["f1_macro"], 4)}
    print(name, res[name]["test"], flush=True)


def main() -> None:
    t0 = time.time()
    cho = normalize_projects(pd.read_csv(PROCESSED / "issues_clean.csv"))
    tawos = normalize_projects(pd.read_csv(PROCESSED / "tawos_clean.csv"))
    res: dict = {
        "data": {
            "choetkiertikul": len(cho),
            "tawos": len(tawos),
            "tawos_class_balance": tawos["sp_fib"].astype(int).astype(str)
                                        .value_counts().sort_index().to_dict(),
        }
    }
    print("cho:", len(cho), "tawos:", len(tawos), flush=True)

    scenario_split(tawos, "tawos_only", res)

    cho_keys = set(cho["issuekey"].astype(str))
    tawos_d = tawos[~tawos["issuekey"].astype(str).isin(cho_keys)]
    tawos_d = tawos_d.reset_index(drop=True)
    res["data"]["tawos_overlap_cho"] = len(tawos) - len(tawos_d)
    res["data"]["tawos_decontaminated"] = len(tawos_d)
    print("tawos без пересечения с cho:", len(tawos_d), flush=True)

    cho_s = cho.assign(source="choetkiertikul")
    tawos_s = tawos_d.assign(source="tawos")
    combined = (pd.concat([cho_s, tawos_s], ignore_index=True)
                  .drop_duplicates(subset="issuekey", keep="first")
                  .reset_index(drop=True))
    res["data"]["combined"] = len(combined)
    print("combined:", len(combined), flush=True)
    scenario_split(combined, "combined", res)

    scenario_transfer(cho, tawos_d, "transfer_cho_to_tawos", res)
    scenario_transfer(tawos_d, cho, "transfer_tawos_to_cho", res)

    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("saved", OUT, f"({res['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
