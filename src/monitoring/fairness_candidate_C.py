
import json
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    average_precision_score
)

from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate
)

# 1. CHARGEMENT DES DONNEES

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

categorical_features = ["code_module"]

numeric_features = [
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
sensitive = df["gender"]

# 2. CONSTRUCTION DU MODELE DE BASE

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

# 3. VALIDATION CROISEE GROUPÉE

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_y = []
all_pred = []
all_gender = []

fold_results = []

print("Evaluation de Candidate C sur 5 plis...")

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    gender_train = sensitive.iloc[train_idx]
    gender_test = sensitive.iloc[test_idx]

    # Modèle de base pour calculer le PR-AUC
    base_model = clone(model)
    base_model.fit(X_train, y_train)

    base_proba = base_model.predict_proba(X_test)[:, 1]

    # Post-traitement Fairness
    mitigator = ThresholdOptimizer(
        estimator=clone(model),
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        predict_method="predict_proba",
        prefit=False
    )

    mitigator.fit(
        X_train,
        y_train,
        sensitive_features=gender_train
    )

    y_pred = mitigator.predict(
        X_test,
        sensitive_features=gender_test,
        random_state=42
    )

    # Performance du pli
    pr_auc = average_precision_score(y_test, base_proba)
    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    fold_results.append({
        "fold": fold,
        "pr_auc": float(pr_auc),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall)
    })

    all_y.extend(y_test.tolist())
    all_pred.extend(y_pred.tolist())
    all_gender.extend(gender_test.tolist())

    print(
        f"Pli {fold} : "
        f"PR-AUC={pr_auc:.4f}, "
        f"Recall={recall:.4f}, "
        f"Precision={precision:.4f}"
    )

# 4. AGREGATION DES PREDICTIONS OUT-OF-FOLD

all_y = np.array(all_y)
all_pred = np.array(all_pred)
all_gender = np.array(all_gender)

# Moyennes des performances sur les 5 plis
mean_metrics = {
    metric: float(np.mean([r[metric] for r in fold_results]))
    for metric in [
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall"
    ]
}

std_metrics = {
    metric: float(np.std([r[metric] for r in fold_results]))
    for metric in mean_metrics
}

# 5. FAIRNESS SUR LES PREDICTIONS OUT-OF-FOLD

fairness_metrics = {
    "selection_rate": selection_rate,
    "true_positive_rate": true_positive_rate,
    "false_positive_rate": false_positive_rate
}

metric_frame = MetricFrame(
    metrics=fairness_metrics,
    y_true=all_y,
    y_pred=all_pred,
    sensitive_features=all_gender
)

differences = metric_frame.difference(
    method="between_groups"
)

FAIRNESS_THRESHOLD = 0.10

gap_results = {
    metric: round(float(value), 4)
    for metric, value in differences.items()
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

# 6. AFFICHAGE DES RESULTATS

print("\n=== PERFORMANCE MOYENNE SUR 5 PLIS ===")

for metric, value in mean_metrics.items():
    print(
        f"{metric:20s}: {value:.4f} "
        f"+/- {std_metrics[metric]:.4f}"
    )

print("\n=== FAIRNESS PAR GROUPE ===")
print(metric_frame.by_group.round(4))

print("\n=== ECARTS ENTRE GROUPES ===")

for metric, gap in gap_results.items():
    print(f"{metric:25s}: {gap:.4f}")

print("\n=== DECISION FAIRNESS ===")

for metric, status in fairness_status.items():
    print(f"{metric:25s}: {status}")

print(f"\nDECISION GLOBALE : {fairness_decision}")

# 7. SAUVEGARDE DU RAPPORT

report = {
    "candidate": "candidate_C",
    "method": "ThresholdOptimizer",
    "constraint": "equalized_odds",
    "objective": "balanced_accuracy_score",
    "sensitive_feature": "gender",
    "validation": "StratifiedGroupKFold, 5 plis, groupes=id_student",
    "n_rows": int(len(df)),
    "performance_mean": {
        k: round(v, 4) for k, v in mean_metrics.items()
    },
    "performance_std": {
        k: round(v, 4) for k, v in std_metrics.items()
    },
    "fold_results": [
        {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in result.items()
        }
        for result in fold_results
    ],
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
    "overall_decision": fairness_decision,
    "note": (
        "PR-AUC calcule sur les probabilites du modele de base. "
        "Les autres performances et la fairness utilisent "
        "les predictions apres ThresholdOptimizer."
    )
}

with open(
    "fairness_candidate_C.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\nRapport sauvegarde dans fairness_candidate_C.json")
