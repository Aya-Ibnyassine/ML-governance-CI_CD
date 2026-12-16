import pandas as pd

keys = ["code_module", "code_presentation", "id_student"]
columns = keys + ["id_site", "date", "sum_click"]

chunks = []
for chunk in pd.read_csv("data/studentVle.csv", usecols=columns, chunksize=200_000):
    chunk = chunk[(chunk["date"] >= 0) & (chunk["date"] < 28)]
    if not chunk.empty:
        chunks.append(chunk)

activity = pd.concat(chunks, ignore_index=True)

# Numéro de semaine : J0-J6 -> 1, J7-J13 -> 2, J14-J20 -> 3, J21-J27 -> 4
activity["week"] = activity["date"] // 7 + 1

# Même agrégation qu'avant
features = activity.groupby(keys).agg(
    total_clicks=("sum_click", "sum"),
    active_days=("date", "nunique"),
    active_resources=("id_site", "nunique"),
).reset_index()

# Clics par semaine : une colonne par semaine, 0 si aucun clic
weekly = (activity.pivot_table(index=keys, columns="week",
                               values="sum_click", aggfunc="sum", fill_value=0)
          .reindex(columns=[1, 2, 3, 4], fill_value=0))
weekly.columns = ["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]
weekly = weekly.reset_index()

features = features.merge(weekly, on=keys, how="left")
features.to_csv("data/activity_features_v2.csv", index=False)

# Vérifications
somme = features[["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]].sum(axis=1)
print("Dimensions :", features.shape)
print("Somme des 4 semaines = total_clicks :", (somme == features["total_clicks"]).all())

old = pd.read_csv("data/activity_features.csv")
print("Même nombre de lignes que l'ancien fichier :", len(old) == len(features))
m = old.merge(features, on=keys, suffixes=("_old", "_new"))
print("total_clicks identique à l'ancien :", (m["total_clicks_old"] == m["total_clicks_new"]).all())