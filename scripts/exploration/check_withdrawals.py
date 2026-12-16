import pandas as pd

registration = pd.read_csv("data/studentRegistration.csv")
students = pd.read_csv("data/studentInfo.csv")

registration["date_registration"] = pd.to_numeric(
    registration["date_registration"], errors="coerce"
)
registration["date_unregistration"] = pd.to_numeric(
    registration["date_unregistration"], errors="coerce"
)

df = students.merge(
    registration,
    on=["code_module", "code_presentation", "id_student"],
    how="left",
    validate="one_to_one"
)

# Désinscription avant ou au jour 27
df["early_unregistration"] = (
    df["date_unregistration"].notna()
    & (df["date_unregistration"] <= 27)
)

# Population éligible à la prédiction
df["eligible"] = (
    (df["date_registration"] <= 27)
    & (
        df["date_unregistration"].isna()
        | (df["date_unregistration"] > 27)
    )
)

print("=== RÉSULTATS FINAUX ET DÉSINSCRIPTIONS ===")
print(pd.crosstab(
    df["final_result"],
    df["early_unregistration"],
    margins=True
))

print("\n=== RÉSULTATS DANS LA POPULATION ÉLIGIBLE ===")
print(df[df["eligible"]]["final_result"].value_counts())

print("\n=== CIBLE DANS LA POPULATION ÉLIGIBLE ===")
print(
    "Futurs abandons :",
    ((df["eligible"]) & (df["final_result"] == "Withdrawn")).sum()
)
print(
    "Autres résultats :",
    ((df["eligible"]) & (df["final_result"] != "Withdrawn")).sum()
)