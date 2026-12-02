"""Held-out outcome validation; no campaign labels enter clustering or model selection.
Run from repository root: python research/outcome_validation.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

BEHAVIOR = ["Recency","MntWines","MntFruits","MntMeatProducts","MntFishProducts",
"MntSweetProducts","MntGoldProds","NumDealsPurchases","NumWebPurchases",
"NumCatalogPurchases","NumStorePurchases","NumWebVisitsMonth"]
DEMOGRAPHICS = ["Income","Year_Birth","Kidhome","Teenhome"]
CATEGORIES = ["Education","Marital_Status"]

def run(path="marketing_campaign.csv"):
    data = pd.read_csv(path, sep="\t").dropna(subset=BEHAVIOR+DEMOGRAPHICS+CATEGORIES+["Response"])
    data = data[(data.Income < 200000) & (data.Year_Birth > 1930)].copy()
    y = data.Response.astype(int).to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=.25, random_state=42, stratify=y)
    results = []
    for name, numeric, categorical, k in [
        ("behavior", BEHAVIOR, [], 2),
        ("mixed", BEHAVIOR+DEMOGRAPHICS, CATEGORIES, 5)]:
        pre = ColumnTransformer([("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)])
        cluster = make_pipeline(pre, PCA(n_components=.9), KMeans(n_clusters=k,n_init=20,random_state=42))
        cluster.fit(data.iloc[train])
        a = cluster.predict(data.iloc[train])
        b = cluster.predict(data.iloc[test])
        # Smoothed training-only empirical response rate for each cluster.
        scores = np.array([(y[train][a==i].sum()+1)/((a==i).sum()+2) for i in range(k)])
        pred = scores[b]
        baseline = np.full(len(test), y[train].mean())
        for label,p in [("cluster",pred),("prevalence",baseline)]:
            results.append(dict(representation=name, predictor=label,
                auc=float(roc_auc_score(y[test],p)), ap=float(average_precision_score(y[test],p)),
                brier=float(brier_score_loss(y[test],p))))
        direct = make_pipeline(ColumnTransformer([("numeric",StandardScaler(),numeric),
            ("categorical",OneHotEncoder(handle_unknown="ignore"),categorical)]),LogisticRegression(max_iter=2000))
        direct.fit(data.iloc[train], y[train])
        p=direct.predict_proba(data.iloc[test])[:,1]
        results.append(dict(representation=name,predictor="direct_logistic",auc=float(roc_auc_score(y[test],p)),
            ap=float(average_precision_score(y[test],p)),brier=float(brier_score_loss(y[test],p))))
    report=dict(n=len(data),train_n=len(train),test_n=len(test),seed=42,results=results,
        caveat="Retrospective random holdout; not temporal, causal, or independent external validation.")
    Path("research/outcome_results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__ == "__main__":
    run()
