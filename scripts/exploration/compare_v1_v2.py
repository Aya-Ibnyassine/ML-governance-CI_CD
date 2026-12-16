import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/final_dataset_v2.csv")
y = df["target"]
groups = df["id_student"]

base = ["num_of_prev_attempts", "studied_credits", "date_registration"]
semaines = ["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]

versions = {
    "v1":  base + ["total_clicks", "active_days", "active_resources"],
    "v2a": base + ["total_clicks", "active_days", "active_resources"] + semaines,
    "v2b": base + ["active_days", "active_resources"] + semaines,
}

splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
plis = list(splitter.split(df, y, groups))

resultats = {}
for nom, num in versions.items():
    X = df[["code_module"] + num]
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["code_module"]),
        ("num", StandardScaler(), num),
    ])
    model = Pipeline([
        ("preprocessor", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lignes = []
    for tr, te in plis:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        proba = m.predict_proba(X.iloc[te])[:, 1]
        pred = m.predict(X.iloc[te])
        lignes.append([average_precision_score(y.iloc[te], proba),
                       recall_score(y.iloc[te], pred),
                       precision_score(y.iloc[te], pred)])
    resultats[nom] = np.array(lignes)

print("\n=== PAR PLI (PR-AUC) ===")
for nom, r in resultats.items():
    print(nom, r[:, 0].round(3))

print("\n=== MOYENNES SUR 5 PLIS ===")
for nom, r in resultats.items():
    print(f"{nom:4s} PR-AUC {r[:,0].mean():.3f} (±{r[:,0].std():.3f}, min {r[:,0].min():.3f})"
          f" | Recall {r[:,1].mean():.3f} (min {r[:,1].min():.3f})"
          f" | Precision {r[:,2].mean():.3f} (min {r[:,2].min():.3f})")

print("\n=== GAIN PAR PLI VS v1 (PR-AUC) ===")
for nom in ["v2a", "v2b"]:
    print(nom, (resultats[nom][:, 0] - resultats["v1"][:, 0]).round(3))