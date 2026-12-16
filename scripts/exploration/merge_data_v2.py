import pandas as pd

# =====================================================
# 1. CHARGEMENT DES DONNEES
# =====================================================

students = pd.read_csv("data/studentInfo.csv")
registration = pd.read_csv("data/studentRegistration.csv")
activity = pd.read_csv("data/activity_features_v2.csv")

print("=== DIMENSIONS INITIALES ===")
print("Students :", students.shape)
print("Registration :", registration.shape)
print("Activity :", activity.shape)


# =====================================================
# 2. PREPARATION DES DATES
# =====================================================

registration["date_registration"] = pd.to_numeric(
    registration["date_registration"], errors="coerce"
)

registration["date_unregistration"] = pd.to_numeric(
    registration["date_unregistration"], errors="coerce"
)


# =====================================================
# 3. FUSION DES DONNEES
# =====================================================

keys = ["code_module", "code_presentation", "id_student"]

# Fusion des informations des étudiants et des inscriptions
df = students.merge(
    registration,
    on=keys,
    how="inner",
    validate="one_to_one"
)

# Ajout des variables d'activité des 28 premiers jours (v2 : avec clics par semaine)
df = df.merge(
    activity,
    on=keys,
    how="left",
    validate="one_to_one"
)

print("\nDimensions après fusion :", df.shape)

print("\n=== ANALYSE DES INSCRIPTIONS EXCLUES ===")

print(
    "Dates d'inscription manquantes :",
    df["date_registration"].isna().sum()
)

print(
    "Inscrits après J27 :",
    (df["date_registration"] > 27).sum()
)

print(
    "Désinscrits à J27 ou avant :",
    (
        df["date_unregistration"].notna()
        & (df["date_unregistration"] <= 27)
    ).sum()
)


# =====================================================
# 4. TRAITEMENT DES ACTIVITES MANQUANTES
# =====================================================

activity_columns = [
    "total_clicks",
    "active_days",
    "active_resources",
    "clicks_w1",
    "clicks_w2",
    "clicks_w3",
    "clicks_w4"
]

df[activity_columns] = df[activity_columns].fillna(0)


# =====================================================
# 5. FILTRAGE DES ETUDIANTS ELIGIBLES A J28
# =====================================================

eligible = (
    (df["date_registration"].notna())
    & (df["date_registration"] <= 27)
    & (
        df["date_unregistration"].isna()
        | (df["date_unregistration"] > 27)
    )
)

df = df[eligible].copy()

print("\n=== FILTRAGE A J28 ===")
print("Nombre d'inscriptions éligibles :", len(df))

print("\n=== ANALYSE DES ACTIVITES ===")

print(
    "Étudiants avec zéro clic :",
    (df["total_clicks"] == 0).sum()
)

print(
    "Étudiants avec zéro jour actif :",
    (df["active_days"] == 0).sum()
)


# =====================================================
# 6. CREATION DE LA VARIABLE CIBLE
# =====================================================

df["target"] = (df["final_result"] == "Withdrawn").astype(int)


# =====================================================
# 7. CONTROLES DE QUALITE
# =====================================================

print("\n=== DATASET FINAL ===")
print("Dimensions :", df.shape)

print("\n=== REPARTITION DE LA CIBLE ===")
print(df["target"].value_counts())
print("\nPourcentages :")
print(df["target"].value_counts(normalize=True) * 100)

print("\n=== VERIFICATION DES DOUBLONS ===")
print("Doublons :", df.duplicated(subset=keys).sum())

print("\n=== VALEURS MANQUANTES DES ACTIVITES ===")
print(df[activity_columns].isnull().sum())

print("\n=== COHERENCE DES SEMAINES ===")
semaines = ["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]
print(
    "Somme des 4 semaines = total_clicks :",
    (df[semaines].sum(axis=1) == df["total_clicks"]).all()
)

print("\n=== DATES D'INSCRIPTION MANQUANTES ===")
print(df["date_registration"].isna().sum())

print("\n=== VERIFICATION DES DATES ===")
print("Inscription après J27 :",
      (df["date_registration"] > 27).sum())

print("Désinscription à J27 ou avant :",
      (df["date_unregistration"].notna()
       & (df["date_unregistration"] <= 27)).sum())

print("\n=== APERCU DU DATASET ===")
print(df.head())


# =====================================================
# 8. SAUVEGARDE DU DATASET FINAL
# =====================================================

df.to_csv("data/final_dataset_v2.csv", index=False)

print("\nFichier final_dataset_v2.csv créé avec succès !")