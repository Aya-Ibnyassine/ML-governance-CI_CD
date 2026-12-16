
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import StratifiedGroupKFold

# 1. Charger les données
df = pd.read_csv("data/final_dataset.csv")

# 2. Définir les variables
features = [
    "code_module",
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources"
]

X = df[features]
y = df["target"]
groups = df["id_student"]

# 3. Séparation Train / Test
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# 4. Définir les colonnes numériques et catégorielles
categorical_features = ["code_module"]

numerical_features = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources"
]

# 5. Prétraitement
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numerical", StandardScaler(), numerical_features)
    ]
)

# 6. Construire le modèle
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# 7. Entraîner le modèle
model.fit(X_train, y_train)

# 8. Faire les prédictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# 9. Évaluer le modèle
print("=== RESULTATS DU MODELE BASELINE ===")
print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
print("Precision :", round(precision_score(y_test, y_pred), 4))
print("Recall    :", round(recall_score(y_test, y_pred), 4))
print("F1-score  :", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC   :", round(roc_auc_score(y_test, y_proba), 4))
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
print("PR-AUC hasard   :", round(average_precision_score(y_test, dummy.predict_proba(X_test)[:, 1]), 3))
proba = model.predict_proba(X_test)[:, 1]
print("PR-AUC baseline :", round(average_precision_score(y_test, proba), 3))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)

print("\n=== MATRICE DE CONFUSION ===")
print(cm)

print("\nTN :", cm[0, 0])
print("FP :", cm[0, 1])
print("FN :", cm[1, 0])
print("TP :", cm[1, 1])

import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, recall_score, precision_score

rows = []
for tr, te in splitter.split(X, y, groups):
    m = clone(model)
    m.fit(X.iloc[tr], y.iloc[tr])
    proba = m.predict_proba(X.iloc[te])[:, 1]
    pred = m.predict(X.iloc[te])
    yt = y.iloc[te]
    rows.append([average_precision_score(yt, proba),
                 recall_score(yt, pred),
                 precision_score(yt, pred)])

rows = np.array(rows)
for i, nom in enumerate(["PR-AUC", "Recall", "Precision"]):
    print(nom, ": moyenne", rows[:, i].mean().round(3),
          "| écart-type", rows[:, i].std().round(3),
          "| min", rows[:, i].min().round(3))