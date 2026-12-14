
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate
)


# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

df = pd.read_csv("data/final_dataset.csv")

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

# Attribut sensible : utilisé uniquement pour l'analyse
sensitive = df["gender"]


# ==========================================
# 2. MEME DECOUPAGE TRAIN / TEST
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

gender_test = sensitive.iloc[test_idx]


# ==========================================
# 3. CONSTRUCTION DU MODELE
# ==========================================

categorical_features = ["code_module"]

numeric_features = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "num",
            StandardScaler(),
            numeric_features
        )
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)


# ==========================================
# 4. ENTRAINEMENT ET PREDICTIONS
# ==========================================

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=== PERFORMANCE GLOBALE ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

print("\n=== EFFECTIFS DU TEST PAR GROUPE ===")
print(gender_test.value_counts())


# ==========================================
# 5. CALCUL DES METRIQUES FAIRNESS
# ==========================================

metrics = {
    "selection_rate": selection_rate,
    "true_positive_rate": true_positive_rate,
    "false_positive_rate": false_positive_rate
}

metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=gender_test
)

print("\n=== METRIQUES PAR GROUPE ===")
print(metric_frame.by_group.round(4))


# ==========================================
# 6. CALCUL DES ECARTS ENTRE GROUPES
# ==========================================

differences = metric_frame.difference(
    method="between_groups"
)

print("\n=== ECARTS ENTRE GROUPES ===")

for metric, difference in differences.items():
    print(f"{metric} : {difference:.4f}")


# ==========================================
# 8. DECISION FAIRNESS ET SAUVEGARDE JSON
# ==========================================

FAIRNESS_THRESHOLD = 0.10

gap_results = {
    metric: round(float(difference), 4)
    for metric, difference in differences.items()
}

fairness_status = {
    metric: (
        "PASS" if gap <= FAIRNESS_THRESHOLD else "FAIL"
    )
    for metric, gap in gap_results.items()
}

fairness_decision = (
    "FAIL"
    if "FAIL" in fairness_status.values()
    else "PASS"
)

fairness_report = {
    "sensitive_feature": "gender",
    "threshold": FAIRNESS_THRESHOLD,
    "group_metrics": {
        str(group): {
            metric: round(float(value), 4)
            for metric, value in row.items()
        }
        for group, row in metric_frame.by_group.iterrows()
    },
    "gaps": gap_results,
    "status": fairness_status,
    "overall_decision": fairness_decision
}

with open("fairness_results.json", "w", encoding="utf-8") as file:
    json.dump(fairness_report, file, indent=4, ensure_ascii=False)

print("\n=== DECISION FAIRNESS ===")

for metric, status in fairness_status.items():
    print(f"{metric:25s}: {status}")

print(f"\nDECISION GLOBALE : {fairness_decision}")
print("Rapport sauvegarde dans fairness_results.json")

# ==========================================
# 7. RAPPEL
# ==========================================

print("\n=== RAPPEL ===")
print("Les écarts sont calculés sur les prédictions du modèle.")
print("Une différence ne signifie pas automatiquement une discrimination.")
