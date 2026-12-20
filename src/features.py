"""Step 3b - feature engineering, skew handling and scaling (all statistics fitted on TRAIN only)."""
import json, joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from config import *

META = ["label", "family", "y", "seen_in_train"]
FLAGS = ["fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number"]

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Domain-derived features. Each one encodes a behaviour that separates floods, scans and spoofing."""
    d = df.copy()
    d["bytes_per_pkt"]   = d["Tot sum"] / d["Number"].clip(lower=1)          # flood packets are tiny and uniform
    d["len_range"]       = d["Max"] - d["Min"]                               # spread of packet sizes
    d["len_cv"]          = d["Std"] / (d["AVG"] + 1e-6)                      # relative variability of packet size
    d["flag_total"]      = d[FLAGS].sum(axis=1)                              # how many TCP flags are in play
    d["syn_ack_ratio"]   = d["syn_count"] / (d["ack_count"] + 1)             # SYN floods: many SYN, few ACK
    d["rst_fin_count"]   = d["rst_count"] + d["fin_count"]                   # teardown activity (scans, RST floods)
    d["proto_other"]     = (1 - d["TCP"] - d["UDP"] - d["ICMP"]).clip(lower=0)  # ARP/GRE/etc.
    ttl = d["Duration"]                                                      # 'Duration' is really the packet TTL
    d["ttl_le64"]        = (ttl <= 64).astype("float32")                     # binning: typical OS TTL defaults
    d["ttl_65_128"]      = ((ttl > 64) & (ttl <= 128)).astype("float32")
    d["ttl_gt128"]       = (ttl > 128).astype("float32")
    return d

def feature_cols(df): return [c for c in df.columns if c not in META]

def fit_pipeline(train_fe: pd.DataFrame):
    cols = feature_cols(train_fe)
    skew = train_fe[cols].skew()
    log_cols = [c for c in cols if skew[c] > 5 and train_fe[c].min() >= 0 and train_fe[c].nunique() > 2]
    tmp = train_fe[cols].copy(); tmp[log_cols] = np.log1p(tmp[log_cols])
    scaler = StandardScaler().fit(tmp)
    return cols, log_cols, scaler

def transform(df_fe, cols, log_cols, scaler=None):
    X = df_fe[cols].copy().astype("float64")
    X[log_cols] = np.log1p(X[log_cols])
    return pd.DataFrame(scaler.transform(X) if scaler is not None else X.values, columns=cols, index=df_fe.index).astype("float32")

if __name__ == "__main__":
    tr = engineer(pd.read_parquet(PROC_DIR / "train.parquet"))
    cols, log_cols, scaler = fit_pipeline(tr)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    json.dump({"features": cols, "log1p_features": log_cols}, open(MODEL_DIR / "feature_pipeline.json", "w"), indent=2)
    for split in ["train", "validation", "test"]:
        fe = engineer(pd.read_parquet(PROC_DIR / f"{split}.parquet"))
        X = transform(fe, cols, log_cols, scaler)
        assert np.isfinite(X.values).all(), f"non-finite values in {split}"
        out = pd.concat([X, fe[[m for m in META if m in fe]]], axis=1)
        out.to_parquet(PROC_DIR / f"{split}_fe.parquet")
        print(split, out.shape)
    print(f"{len(cols)} features after engineering; log1p applied to {len(log_cols)}: {log_cols}")
