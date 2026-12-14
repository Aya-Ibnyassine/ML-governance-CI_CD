
import pandas as pd

# Charger les informations des étudiants
df = pd.read_csv("data/studentInfo.csv")

# Créer la cible binaire
df["target"] = (df["final_result"] == "Withdrawn").astype(int)

# Vérifier les résultats
print("Dimensions :", df.shape)

print("\nRépartition de la cible :")
print(df["target"].value_counts())

print("\nPourcentages :")
print(df["target"].value_counts(normalize=True) * 100)

# Sauvegarder
df.to_csv("data/students_target.csv", index=False)

print("\nFichier students_target.csv créé avec succès !")
