
import pandas as pd

# Durée des cours
courses = pd.read_csv("data/courses.csv")

print("=== DURÉE DES COURS ===")
print(courses["module_presentation_length"].describe())

print("\nDurée par présentation :")
print(courses.to_string(index=False))

# Périodes d'activité
vle = pd.read_csv(
    "data/studentVle.csv",
    usecols=["code_presentation", "date"]
)

print("\n=== PÉRIODES D'ACTIVITÉ ===")
print(vle.groupby("code_presentation")["date"].agg(
    ["min", "max", "count"]
))

# Dates de désinscription
registration = pd.read_csv(
    "data/studentRegistration.csv"
)

registration["date_unregistration"] = pd.to_numeric(
    registration["date_unregistration"],
    errors="coerce"
)

print("\n=== DÉSINSCRIPTIONS ===")
print(registration["date_unregistration"].describe())

print("\nNombre de désinscriptions avant J28 :",
      ((registration["date_unregistration"] >= 0) &
       (registration["date_unregistration"] <= 28)).sum())
