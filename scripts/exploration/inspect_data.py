
import pandas as pd
import os

data_dir = "data"

for file in os.listdir(data_dir):
    if file.endswith(".csv"):
        path = os.path.join(data_dir, file)
        df = pd.read_csv(path, nrows=5)

        print(f"\n{'='*50}")
        print(f"Fichier : {file}")
        print("Colonnes :", df.columns.tolist())
        print("Exemple :")
        print(df.head(2))
