
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score
)

# 1. Charger les données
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

# 2. Définir les modèles
numeric_features = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources"
]

def make_preprocessor(scale):
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         ["code_module"]),
        ("numerical", StandardScaler() if scale else "passthrough",
         numeric_features)
    ])

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", make_preprocessor(True)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", make_preprocessor(False)),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("preprocessor", make_preprocessor(False)),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])
}

# 3. Validation croisée groupée
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for model_name, model in models.items():
    print(f"\n=== {model_name} ===")

    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "pr_auc": average_precision_score(y_test, y_proba),
            "recall": recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred)
        }

        fold_metrics.append(metrics)

        print(
            f"Fold {fold}: "
            f"PR-AUC={metrics['pr_auc']:.3f}, "
            f"Recall={metrics['recall']:.3f}, "
            f"Precision={metrics['precision']:.3f}"
        )

    summary = {
        "Model": model_name,
        "PR-AUC moyen": sum(m["pr_auc"] for m in fold_metrics) / 5,
        "Recall moyen": sum(m["recall"] for m in fold_metrics) / 5,
        "Precision moyenne": sum(m["precision"] for m in fold_metrics) / 5
    }

    results.append(summary)

# 4. Comparaison finale
print("\n=== COMPARAISON FINALE ===")
comparison = pd.DataFrame(results)
print(comparison.round(4).to_string(index=False))
