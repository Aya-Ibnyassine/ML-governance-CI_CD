import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Données (v1) et variables du modèle candidat
df = pd.read_csv("data/final_dataset.csv")

categorical = ["code_module"]
numerical = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources",
]

X = df[categorical + numerical]
y = df["target"]
groups = df["id_student"]

# 2. Modèle candidat : régression logistique, sans log1p
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numerical),
])

model = Pipeline([
    ("preprocessor", preprocess),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )),
])

# 3. Validation croisée groupée par étudiant (5 plis)
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for train_idx, test_idx in splitter.split(X, y, groups):
    m = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
    proba = m.predict_proba(X.iloc[test_idx])[:, 1]
    pred = m.predict(X.iloc[test_idx])
    y_te = y.iloc[test_idx]
    rows.append([
        average_precision_score(y_te, proba),
        recall_score(y_te, pred),
        precision_score(y_te, pred),
    ])

rows = np.array(rows)

# 4. Écriture de metrics.json
metrics = {
    "model": "LogisticRegression (class_weight=balanced, sans log1p)",
    "dataset": "data/final_dataset.csv",
    "validation": "StratifiedGroupKFold, 5 plis, groupes = id_student, random_state=42",
    "n_rows": int(len(df)),
    "pr_auc": round(float(rows[:, 0].mean()), 4),
    "recall": round(float(rows[:, 1].mean()), 4),
    "precision": round(float(rows[:, 2].mean()), 4),
    "pr_auc_std": round(float(rows[:, 0].std()), 4),
    "pr_auc_min": round(float(rows[:, 0].min()), 4),
    "recall_min": round(float(rows[:, 1].min()), 4),
    "precision_min": round(float(rows[:, 2].min()), 4),
}

with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

print("=== METRIQUES DU MODELE CANDIDAT (moyenne sur 5 plis) ===")
for cle in ["pr_auc", "recall", "precision", "pr_auc_min", "recall_min", "precision_min"]:
    print(f"{cle:14s} : {metrics[cle]}")
print("\nFichier metrics.json créé.")