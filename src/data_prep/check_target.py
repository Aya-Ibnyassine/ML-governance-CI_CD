
import pandas as pd

df = pd.read_csv("data/studentInfo.csv")

print("Nombre d'étudiants :", len(df))

print("\nRépartition des résultats :")
print(df["final_result"].value_counts())

print("\nPourcentages :")
print(df["final_result"].value_counts(normalize=True) * 100)

print("\nValeurs manquantes :")
print(df.isnull().sum())
