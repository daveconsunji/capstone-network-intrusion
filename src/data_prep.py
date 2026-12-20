"""Step 3a - load raw CSVs, clean, and write float32 parquet files.

* Train: stratified 20% sample (by label) of the official training split.
* Validation / test: used in full (the official splits are kept untouched).
* Cleaning: exact duplicate rows removed inside each split; constant/duplicate columns dropped;
  val/test rows whose feature vector also appears in the training sample are FLAGGED (not removed)
  so that results can be reported with and without them.
"""
import numpy as np, pandas as pd
from config import *

def feature_hash(df):
    return pd.util.hash_pandas_object(df.drop(columns=[c for c in ["label"] if c in df]), index=False).values

def load_train_sample():
    parts = []
    for ch in pd.read_csv(RAW_DIR / "train" / "train.csv", chunksize=500_000):
        parts.append(ch.groupby("label", group_keys=False).sample(frac=TRAIN_FRAC, random_state=SEED))
    return pd.concat(parts, ignore_index=True)

def clean(df, name):
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=CONSTANT_COLS + DUPLICATE_COLS)
    print(f"{name}: {n0:,} -> {len(df):,} rows after dropping {n0-len(df):,} exact duplicates; {df.shape[1]-1} features")
    return df

def finish(df, seen=None):
    df = df.copy()
    df["family"] = df["label"].map(family_of)
    df["y"] = (df["label"] != "BenignTraffic").astype("int8")
    if seen is not None:
        df["seen_in_train"] = seen
    feats = [c for c in df.columns if c not in ("label", "family", "y", "seen_in_train")]
    df[feats] = df[feats].astype("float32")
    return df

if __name__ == "__main__":
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    tr = clean(load_train_sample(), "train(20% sample)")
    train_hashes = set(feature_hash(tr))
    finish(tr).to_parquet(PROC_DIR / "train.parquet")
    for split in ["validation", "test"]:
        raw = pd.read_csv(RAW_DIR / split / f"{split}.csv")
        df = clean(raw, split)
        h = feature_hash(df)            # hash the cleaned frame so columns match the training hashes
        seen = np.isin(h, np.fromiter(train_hashes, dtype="uint64"))
        print(f"  {split}: {seen.sum():,} rows ({100*seen.mean():.2f}%) share a feature vector with the training sample")
        finish(df, seen).to_parquet(PROC_DIR / f"{split}.parquet")
