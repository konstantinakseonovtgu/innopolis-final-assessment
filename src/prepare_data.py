from pathlib import Path

import pandas as pd

from src.utils.text_utils import clean_text, to_fib

PROCESSED = Path("data/processed")

def build_main(raw_dir: Path = Path("data/raw")) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*.csv")):
        dataset = pd.read_csv(path)
        dataset["project"] = path.stem
        frames.append(dataset)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="issuekey")
    df["title_clean"] = df["title"].fillna("").map(clean_text)
    df["description_clean"] = df["description"].fillna("").map(clean_text)
    df["text"] = (df["title_clean"] + " " + df["description_clean"]).str.strip()
    df = df[df["text"].str.len() > 0]
    df["has_description"] = (df["description_clean"].str.len() > 0).astype(int)
    df["title_len"] = df["title_clean"].str.len()
    df["desc_len"] = df["description_clean"].str.len()
    df["text_words"] = df["text"].str.split().str.len()
    df["sp_fib"] = df["storypoint"].map(to_fib)
    return df[["issuekey", "project", "title_clean", "description_clean", "text",
               "has_description", "title_len", "desc_len", "text_words",
               "storypoint", "sp_fib"]].reset_index(drop=True)


def build_external(external_dir: Path = Path("data/raw/external")) -> pd.DataFrame:
    frames = []
    for path in sorted(external_dir.glob("*_porru.csv")):
        dataset = pd.read_csv(path)
        dataset = dataset[dataset["storypoint"].notna()].copy()
        dataset["project"] = path.stem.replace("_porru", "")
        frames.append(dataset[["issuekey", "project", "context", "storypoint"]])
    df = pd.concat(frames, ignore_index=True)
    df["description_clean"] = df["context"].fillna("").map(clean_text)
    df["title_clean"] = df["description_clean"].str.slice(0, 120)
    df["text"] = df["description_clean"]
    df = df[df["text"].str.len() > 0]
    df["has_description"] = (df["description_clean"].str.len() > 0).astype(int)
    df["title_len"] = df["title_clean"].str.len()
    df["desc_len"] = df["description_clean"].str.len()
    df["text_words"] = df["text"].str.split().str.len()
    df["sp_fib"] = df["storypoint"].map(to_fib)
    return df[["issuekey", "project", "title_clean", "description_clean", "text",
               "has_description", "title_len", "desc_len", "text_words",
               "storypoint", "sp_fib"]].reset_index(drop=True)


def build_tawos(tawos_path: Path = Path("data/raw/tawos/tawos_issues.csv")) -> pd.DataFrame:
    dataset = pd.read_csv(tawos_path)
    dataset = dataset.drop_duplicates(subset="issuekey")
    dataset["title_clean"] = dataset["title"].fillna("").map(clean_text)
    dataset["description_clean"] = dataset["description"].fillna("").map(clean_text)
    dataset["text"] = (dataset["title_clean"] + " " + dataset["description_clean"]).str.strip()
    dataset = dataset[dataset["text"].str.len() > 0]
    dataset["has_description"] = (dataset["description_clean"].str.len() > 0).astype(int)
    dataset["title_len"] = dataset["title_clean"].str.len()
    dataset["desc_len"] = dataset["description_clean"].str.len()
    dataset["text_words"] = dataset["text"].str.split().str.len()
    dataset["sp_fib"] = dataset["storypoint"].map(to_fib)
    return dataset[["issuekey", "project", "title_clean", "description_clean", "text",
              "has_description", "title_len", "desc_len", "text_words",
              "storypoint", "sp_fib"]].reset_index(drop=True)


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    main_df = build_main()
    main_df.to_csv(PROCESSED / "issues_clean.csv", index=False)
    print("issues_clean:", len(main_df))
    ext_df = build_external()
    ext_df.to_csv(PROCESSED / "external_clean.csv", index=False)
    print("external_clean:", len(ext_df))
    tawos_path = Path("data/raw/tawos/tawos_issues.csv")
    if tawos_path.exists():
        tawos_df = build_tawos(tawos_path)
        main_keys = set(main_df["issuekey"].astype(str))
        overlap = tawos_df["issuekey"].astype(str).isin(main_keys)
        tawos_df = tawos_df[~overlap]
        print("tawos пересечений с основным датасетом удалено:", int(overlap.sum()))
        tawos_df.to_csv(PROCESSED / "tawos_clean.csv", index=False)
        print("tawos_clean:", len(tawos_df))