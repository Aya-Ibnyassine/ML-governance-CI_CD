import pandas as pd

df = pd.read_csv("data/final_dataset.csv")

print(df.groupby("code_presentation").agg(
    n=("target", "size"),
    taux_abandon=("target", "mean"),
    clics_moyens=("total_clicks", "mean"),
    clics_medians=("total_clicks", "median"),
    jours_actifs_moyens=("active_days", "mean"),
).round(3))

print()
print(pd.crosstab(df["code_presentation"], df["code_module"]))