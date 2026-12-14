
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from fairlearn.postprocessing import ThresholdOptimizer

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
gender = df["gender"]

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
gender_train = gender.iloc[train_idx]
gender_test = gender.iloc[test_idx]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["code_module"]),
        ("num", StandardScaler(), [
            "num_of_prev_attempts",
            "studied_credits",
            "date_registration",
            "total_clicks",
            "active_days",
            "active_resources"
        ])
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

opt = ThresholdOptimizer(
    estimator=model,
    constraints="equalized_odds",
    objective="balanced_accuracy_score",
    predict_method="predict_proba"
)

opt.fit(
    X_train,
    y_train,
    sensitive_features=gender_train
)

pmf = opt._pmf_predict(
    X_test,
    sensitive_features=gender_test
)

print("=== VERIFICATION DES PROBABILITES ===")
print("Shape :", pmf.shape)
print("\nPremieres lignes :")
print(pmf[:5])
print("\nSommes des lignes :")
print(pmf[:5].sum(axis=1))
