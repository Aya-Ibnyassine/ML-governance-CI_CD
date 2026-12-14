
import pandas as pd
import os

# Fichiers
input_file = "data/studentVle.csv"
output_file = "data/activity_features.csv"

# Colonnes nécessaires uniquement
columns = [
    "code_module",
    "code_presentation",
    "id_student",
    "id_site",
    "date",
    "sum_click"
]

# Lire les données par morceaux
chunks = []

print("Lecture des activités des 28 premiers jours...")

for chunk in pd.read_csv(input_file, usecols=columns, chunksize=200_000):

    # Conserver les interactions des jours 0 à 28
    chunk = chunk[
        (chunk["date"] >= 0) &
        (chunk["date"] < 28)
    ]

    if not chunk.empty:
        chunks.append(chunk)

# Regrouper les données
activity = pd.concat(chunks, ignore_index=True)

features = activity.groupby(
    ["code_module", "code_presentation", "id_student"]
).agg(
    total_clicks=("sum_click", "sum"),
    active_days=("date", "nunique"),
    active_resources=("id_site", "nunique")
).reset_index()

# Sauvegarder
features.to_csv(output_file, index=False)

print("\nDimensions :", features.shape)
print("\nAperçu :")
print(features.head())

print("\nFichier activity_features.csv créé !")
