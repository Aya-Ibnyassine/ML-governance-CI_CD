
import pandas as pd

df = pd.read_csv("data/studentRegistration.csv")

# Convertir les dates
df["date_registration"] = pd.to_numeric(
    df["date_registration"], errors="coerce"
)

df["date_unregistration"] = pd.to_numeric(
    df["date_unregistration"], errors="coerce"
)

print("=== DATES D'INSCRIPTION ===")
print(df["date_registration"].describe())

print("\n=== DATES DE DÉSINSCRIPTION ===")
print(df["date_unregistration"].describe())

# Étudiants inscrits au plus tard à J27
registered = df["date_registration"] <= 27

# Étudiants encore inscrits après la fenêtre
not_withdrawn = (
    df["date_unregistration"].isna() |
    (df["date_unregistration"] > 27)
)

eligible = registered & not_withdrawn

print("\n=== ÉLIGIBILITÉ À J28 ===")
print("Total des inscriptions :", len(df))
print("Inscrits au plus tard à J27 :", registered.sum())
print("Encore inscrits après J27 :", not_withdrawn.sum())
print("Éligibles à la prédiction :", eligible.sum())
print("Exclus :", (~eligible).sum())
