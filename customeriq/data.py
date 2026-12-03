import hashlib
import numpy as np
import pandas as pd
import duckdb
from sklearn.model_selection import StratifiedKFold
from .config import ROOT, RUN, HANDOFF, SETTINGS
from .io import dump, csv, sha, read

SPEND = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
CHANNEL = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
BEHAVIOR = ["Recency", *SPEND, "NumDealsPurchases", *CHANNEL, "NumWebVisitsMonth"]
DEMOGRAPHIC = ["Year_Birth", "Income", "Kidhome", "Teenhome", "Education", "Marital_Status"]
EXCLUDED = ["ID", "Dt_Customer", "Response", "Complain", "Z_CostContact", "Z_Revenue", *[f"AcceptedCmp{i}" for i in range(1, 6)]]
ENGINEERED = ["total_spend", "purchase_frequency", "spend_concentration", "deal_ratio", "engagement", *[f"share_{c}" for c in SPEND], *[f"proportion_{c}" for c in CHANNEL]]
FEATURE_SETS = {"behavioral": BEHAVIOR + ENGINEERED, "demographic": DEMOGRAPHIC,
                "rfm": ["Recency", "purchase_frequency", "total_spend"],
                "mixed": BEHAVIOR + ENGINEERED + DEMOGRAPHIC,
                "nonredundant": ["Recency", "purchase_frequency", "total_spend", "spend_concentration", "deal_ratio", "engagement"]}

def engineer(df):
    out = df.copy()
    out["total_spend"] = out[SPEND].sum(axis=1, min_count=1)
    # Deals overlap channel counts; do not double count them as purchases.
    out["purchase_frequency"] = out[CHANNEL].sum(axis=1, min_count=1)
    den = out.total_spend.replace(0, np.nan)
    for col in SPEND: out[f"share_{col}"] = out[col].div(den).fillna(0)
    out["spend_concentration"] = out[[f"share_{c}" for c in SPEND]].pow(2).sum(axis=1)
    for col in CHANNEL: out[f"proportion_{col}"] = out[col].div(out.purchase_frequency.replace(0, np.nan)).fillna(0)
    out["deal_ratio"] = out.NumDealsPurchases.div(out.purchase_frequency.replace(0, np.nan)).fillna(0)
    out["engagement"] = out.NumWebVisitsMonth
    return out

def audit_and_split():
    RUN.mkdir(parents=True, exist_ok=True)
    raw_path = ROOT / "marketing_campaign.csv"
    raw = pd.read_csv(raw_path, sep="\t")
    required = BEHAVIOR + DEMOGRAPHIC + EXCLUDED
    if set(required) - set(raw): raise ValueError("Dataset schema missing required fields")
    if not raw.Response.isin([0, 1]).all(): raise ValueError("Nonbinary response")
    for c in BEHAVIOR + ["Income", "Kidhome", "Teenhome"]:
        if (pd.to_numeric(raw[c], errors="raise").dropna() < 0).any(): raise ValueError(f"Negative {c}")
    dates = pd.to_datetime(raw.Dt_Customer, format="%d-%m-%Y", errors="coerce")
    nonid = raw.drop(columns="ID")
    duplicates = nonid.duplicated()
    cleaned = raw.loc[~duplicates].copy()
    predictor = cleaned.drop(columns=["ID", "Response"])
    keys = predictor.fillna("<missing>").astype(str).agg("|".join, axis=1).map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    conflicting = cleaned.groupby(keys).Response.transform("nunique") > 1
    cleaned = cleaned.loc[~conflicting].copy()
    cleaned["row_key"] = keys.loc[~conflicting].values
    cleaned = cleaned.sort_values("row_key").reset_index(drop=True)
    # Also prevent identical PRIMARY model covariates crossing partitions.
    # They may have distinct response or campaign metadata: use grouped splits.
    from sklearn.model_selection import StratifiedGroupKFold
    groups = pd.util.hash_pandas_object(cleaned[BEHAVIOR + DEMOGRAPHIC], index=False).astype(str)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=SETTINGS.seed)
    dev, test = next(split.split(cleaned, cleaned.Response, groups))
    cleaned["partition"] = "development"
    cleaned.loc[test, "partition"] = "holdout"
    cleaned["group_key"] = groups
    report = {"raw_rows": len(raw), "columns": len(raw.columns), "sha256": sha(raw_path),
        "identical_nonid_duplicates_removed": int(duplicates.sum()), "conflicting_rows_quarantined": int(conflicting.sum()),
        "clean_rows": len(cleaned), "development_n": len(dev), "holdout_n": len(test),
        "missing_by_column": raw.isna().sum().to_dict(), "invalid_enrollment_dates": int(dates.isna().sum()),
        "constant_columns": [c for c in raw if raw[c].nunique()==1],
        "income_over_200000": int((raw.Income > 200000).sum()), "birth_before_1930": int((raw.Year_Birth < 1930).sum()),
        "deals_exceed_channel_purchases": int((raw.NumDealsPurchases > raw[CHANNEL].sum(axis=1)).sum()),
        "warnings": ["Feature observation windows and response time not verified", "Outliers retained; robust preprocessing compared", "Public dataset license not independently established", "Grouped primary covariates; split differs from simple stratified protocol to prevent duplicate leakage"]}
    frozen=(RUN/"selection_freeze.json").exists()
    partitions=cleaned[["row_key", "group_key", "partition"]]
    if frozen:
        # Audit is allowed after release, but archived evidence must remain byte
        # stable across operating systems and repeated API/test setup.
        archived=read(HANDOFF/"DATA_QUALITY_REPORT.json")
        if archived!=report:raise ValueError("Frozen dataset audit differs; use a new research version")
        old=pd.read_csv(RUN/"splits.csv",dtype=str)
        if not old.equals(partitions.astype(str)):raise ValueError("Frozen partition assignments differ")
    else:
        dump(HANDOFF / "DATA_QUALITY_REPORT.json", report)
        csv(RUN / "splits.csv", partitions)
    features = engineer(cleaned)
    with duckdb.connect(str(RUN / "customeriq.duckdb")) as db:
        safe = features.drop(columns=["ID", "Dt_Customer"])
        db.register("source", safe)
        db.execute("CREATE OR REPLACE TABLE customers AS SELECT * FROM source")
        db.execute("CREATE OR REPLACE VIEW segment_inputs AS SELECT row_key, Recency, purchase_frequency, total_spend FROM customers")
    registry=[]
    for c in features:
        registry.append({"feature": c, "role": "excluded" if c in EXCLUDED or c in ["row_key","partition","group_key"] else "candidate",
            "sets": "|".join(k for k,v in FEATURE_SETS.items() if c in v),
            "timing": "unverified retrospective aggregate" if c in BEHAVIOR+ENGINEERED else "static or excluded",
            "formula": "deterministic; see customeriq/data.py" if c in ENGINEERED else "raw",
            "missing": int(features[c].isna().sum())})
    if not frozen:
        csv(HANDOFF / "FEATURE_REGISTRY.csv", registry)
        dump(RUN / "dataset_version.json", {"version":"marketing-tsv-v1", "raw_sha256":report["sha256"], "splits_sha256":sha(RUN/"splits.csv")})
    return features
