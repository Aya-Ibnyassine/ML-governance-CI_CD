
import pandas as pd

# 1. Charger les données
df = pd.read_csv("data/final_dataset.csv")

# 2. Vérifier les groupes sensibles
print("=== GROUPES DE GENRE ===")
print(df["gender"].value_counts(dropna=False))

# 3. Calculer les effectifs et taux d'abandon
print("\n=== ANALYSE PAR GROUPE ===")

fairness_summary = (
    df.groupby("gender", dropna=False)
    .agg(
        total_students=("target", "count"),
        withdrawals=("target", "sum"),
        withdrawal_rate=("target", "mean")
    )
)

fairness_summary["withdrawal_rate"] *= 100

print(fairness_summary.round(2))

# 4. Vérifier les valeurs manquantes
print("\n=== VALEURS MANQUANTES ===")
print(df["gender"].isnull().sum())
