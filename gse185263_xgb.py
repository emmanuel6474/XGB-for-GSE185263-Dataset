#!/usr/bin/env python3
from pathlib import Path
import gzip, re, requests, warnings, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    balanced_accuracy_score, matthews_corrcoef,
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
RNG = 42
THREADS = 8
OUTDIR = Path("figures1")
OUTDIR.mkdir(exist_ok=True)

BASE = ("https://www.ncbi.nlm.nih.gov/geo/download/"
        "?acc=GSE185263&format=file&file={}").format
FILES = {
    "series": "GSE185263_series_matrix.txt.gz",
    "counts": "GSE185263_raw_counts.csv.gz",
}

def fetch(name: str) -> Path:
    path = Path(name)
    if path.exists():
        return path
    url = BASE(name)
    print(f"Downloading {name} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(path, "wb") as f, tqdm(total=total, unit="B",
                                         unit_scale=True,
                                         unit_divisor=1024) as bar:
            for chunk in r.iter_content(8192):
                f.write(chunk)
                bar.update(len(chunk))
    return path

series_path = fetch(FILES["series"])
counts_path = fetch(FILES["counts"])

with gzip.open(series_path, "rt", encoding="utf-8", errors="ignore") as fh:
    header = []
    for line in fh:
        header.append(line.rstrip("\n"))
        if line.startswith("!series_matrix_table_begin"):
            break

sample_ids = [
    t.strip('"')
    for t in next(l for l in header if l.startswith("!Sample_title"))
        .split("\t")[1:]
]
sofa_line = next(
    l for l in header
    if l.startswith("!Sample_characteristics_ch1")
    and "sofa 24h post admisssion" in l.lower()
)
sofa_vals = [
    int(m.group(1)) if (m := re.search(r":\s*([0-9]+)", c)) else None
    for c in sofa_line.split("\t")[1:]
]

idx_high = [i for i, v in enumerate(sofa_vals) if v is not None and v >= 5]
idx_low  = [i for i, v in enumerate(sofa_vals) if v is not None and v <= 1]
selected_ids = [sample_ids[i] for i in idx_high + idx_low]
y = np.array([1] * len(idx_high) + [0] * len(idx_low))

print(f"High ≥5: {len(idx_high)}   Low ≤1: {len(idx_low)}")

with gzip.open(counts_path, "rt") as fh:
    counts = pd.read_csv(fh, index_col=0)

counts = counts.loc[:, selected_ids]
counts = counts.loc[:, counts.sum() >= 10]
expr = np.log2((counts / counts.sum()) * 1e6 + 1).T.astype(np.float32)

def map_ensembl_to_symbol(ids):
    endpoint = "https://mygene.info/v3/query"
    mapping = {}
    for i in range(0, len(ids), 1000):
        chunk = ids[i : i + 1000]
        q = {
            "scopes": "ensembl.gene,ensembl.transcript,ensembl.protein",
            "fields": "symbol",
            "species": "human",
            "size": len(chunk),
            "q": ",".join(chunk),
        }
        r = requests.post(endpoint, data=q, timeout=40)
        if r.status_code == 200:
            for hit in r.json():
                if "symbol" in hit:
                    mapping[hit["query"]] = hit["symbol"]
        time.sleep(1)
    return mapping

if expr.columns.str.startswith(("ENS", "ENSG", "ENST", "ENSP")).any():
    expr = expr.rename(columns=map_ensembl_to_symbol(expr.columns))

var_idx = expr.var().nlargest(1000).index
X = expr[var_idx]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RNG
)

xgb = XGBClassifier(
    n_estimators=690,
    max_depth=9,
    learning_rate=0.25,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    n_jobs=THREADS,
    random_state=RNG,
)
xgb.fit(X_tr, y_tr)
proba = xgb.predict_proba(X_te)[:, 1]
auc = roc_auc_score(y_te, proba)

fpr, tpr, _ = roc_curve(y_te, proba)
plt.figure(figsize=(4, 4))
plt.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC – XGBoost (1000 var-genes)")
plt.legend()
plt.tight_layout()
plt.savefig(OUTDIR / "roc_curve.png", dpi=300)
plt.close()

thr = 0.10
pred = (proba >= thr).astype(int)
cm = confusion_matrix(y_te, pred)
tn, fp, fn, tp = cm.ravel()

plt.figure(figsize=(3.5, 3.5))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(
            j, i, cm[i, j], ha="center", va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
            fontsize=13,
        )
plt.xticks([0, 1], ["Low\n(pred)", "High\n(pred)"])
plt.yticks([0, 1], ["Low\n(true)", "High\n(true)"])
plt.title("Confusion Matrix (thr=0.10)")
plt.tight_layout()
plt.savefig(OUTDIR / "confusion_matrix.png", dpi=300)
plt.close()

bacc = balanced_accuracy_score(y_te, pred)
mcc = matthews_corrcoef(y_te, pred)
acc = (tp + tn) / cm.sum()

print("\nMetrics (test, thr 0.10)")
print(f"AUC      : {auc:.3f}")
print(f"Accuracy : {acc:.3f}")
print(f"BAcc     : {bacc:.3f}   (Δ={acc - bacc:+.3f})")
print(f"MCC      : {mcc:.3f}")
print(f"Sens     : {tp / (tp + fn):.3f}")
print(f"Spec     : {tn / (tn + fp):.3f}")

imp = pd.Series(xgb.feature_importances_, index=var_idx).nlargest(20)
plt.figure(figsize=(6, 5))
imp.sort_values().plot.barh()
plt.xlabel("Gain importance")
plt.title("Top-20 gene importances")
plt.tight_layout()
plt.savefig(OUTDIR / "xgb_top20_importances.png", dpi=300)
plt.close()

explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_te)

shap.summary_plot(shap_values, X_te, plot_type="bar",
                  show=False, max_display=20)
plt.tight_layout()
plt.savefig(OUTDIR / "shap_bar.png", dpi=300)
plt.close()

shap.summary_plot(shap_values, X_te, show=False, max_display=20)
plt.tight_layout()
plt.savefig(OUTDIR / "shap_beeswarm.png", dpi=300)
plt.close()

print("\nFigures saved in", OUTDIR.resolve())
for f in OUTDIR.glob("*.png"):
    print(" ", f.name)
