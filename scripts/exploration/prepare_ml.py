import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("data/final_dataset.csv")

features = [
    "code_module",
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "active_resources",
]

X = df[features]
y = df["target"]
groups = df["id_student"]

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Train :", X_train.shape, " Test :", X_test.shape)
print("Taux d'abandon train :", round(y_train.mean() * 100, 2), "%")
print("Taux d'abandon test  :", round(y_test.mean() * 100, 2), "%")

communs = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
print("Étudiants présents dans train ET test :", len(communs))