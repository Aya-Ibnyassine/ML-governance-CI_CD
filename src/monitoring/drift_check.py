
import pandas as pd
import json
import numpy as np
from scipy.stats import ks_2samp


# =====================================================
# 1. FONCTION DE CALCUL DU PSI
# =====================================================

def calculate_psi(reference, current, bins=10):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    # Supprimer les valeurs manquantes
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Les populations ne doivent pas être vides.")

    # Calculer les bornes à partir de la référence
    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1)
    )

    inner_edges = np.unique(quantiles[1:-1])

    # Inclure toutes les valeurs
    edges = np.concatenate((
        [-np.inf],
        inner_edges,
        [np.inf]
    ))

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # Lissage
    epsilon = 1e-6

    ref_pct = (ref_counts + epsilon) / (
        len(reference) + epsilon * len(ref_counts)
    )

    cur_pct = (cur_counts + epsilon) / (
        len(current) + epsilon * len(cur_counts)
    )

    psi = np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    )

    return psi


# =====================================================
# 2. CHARGEMENT DES DONNEES
# =====================================================

df = pd.read_csv("data/final_dataset.csv")

features = [
    "total_clicks",
    "active_days",
    "active_resources",
    "date_registration",
    "studied_credits",
    "num_of_prev_attempts"
]

reference = df[
    df["code_presentation"].isin(["2013B", "2013J"])
].copy()

current = df[
    df["code_presentation"].isin(["2014B", "2014J"])
].copy()


# =====================================================
# 3. INFORMATIONS SUR LES POPULATIONS
# =====================================================

print("=== POPULATION DE REFERENCE ===")
print("Présentations :", reference["code_presentation"].unique())
print("Nombre d'observations :", len(reference))

print("\n=== POPULATION DE COMPARAISON ===")
print("Présentations :", current["code_presentation"].unique())
print("Nombre d'observations :", len(current))


# =====================================================
# 4. VERIFICATION DES VALEURS MANQUANTES
# =====================================================

print("\n=== VERIFICATION DES VARIABLES ===")

print("Reference :")
print(reference[features].isnull().sum())

print("\nCurrent :")
print(current[features].isnull().sum())

if reference[features].isnull().any().any():
    raise ValueError("Valeurs manquantes dans la référence.")

if current[features].isnull().any().any():
    raise ValueError("Valeurs manquantes dans la population actuelle.")


# =====================================================
# 5. CALCUL DU PSI
# =====================================================

print("\n=== RESULTATS PSI PAR VARIABLE ===")

psi_results = {}

for feature in features:

    psi = calculate_psi(
        reference[feature],
        current[feature]
    )

    if psi < 0.10:
        status = "PASS"
        interpretation = "STABLE"

    elif psi <= 0.25:
        status = "WARNING"
        interpretation = "DRIFT MODERE"

    else:
        status = "FAIL"
        interpretation = "DRIFT IMPORTANT"

    psi_results[feature] = {
        "psi": round(float(psi), 4),
        "status": status,
        "interpretation": interpretation
    }

    print(
        f"{feature:25s} : "
        f"PSI = {psi:.4f} -> {status} ({interpretation})"
    )


# =====================================================
# 6. TEST DE CALIBRATION
# =====================================================

print("\n=== TEST DE CALIBRATION ===")

reference_a = reference.sample(
    frac=0.5,
    random_state=42
)

reference_b = reference.drop(reference_a.index)

calibration_results = {}

for feature in features:

    psi = calculate_psi(
        reference_a[feature],
        reference_b[feature]
    )

    calibration_results[feature] = round(float(psi), 4)

    print(f"{feature:25s} : {psi:.4f}")


# ==============================
# 7. SURVEILLANCE CATEGORIELLE
# ==============================

reference_modules = set(reference["code_module"].dropna().unique())
current_modules = set(current["code_module"].dropna().unique())

new_modules = current_modules - reference_modules
missing_modules = reference_modules - current_modules

categorical_results = {
    "feature": "code_module",
    "reference_categories": sorted(reference_modules),
    "current_categories": sorted(current_modules),
    "new_categories": {},
    "missing_categories": sorted(missing_modules),
    "decision": "ALERT" if new_modules or missing_modules else "PASS"
}

for module in sorted(new_modules):
    proportion = (
        (current["code_module"] == module).sum()
        / len(current)
    ) * 100

    categorical_results["new_categories"][module] = {
        "count": int((current["code_module"] == module).sum()),
        "proportion_percent": round(float(proportion), 2),
        "status": "NEW_CATEGORY"
    }

print("\n=== SURVEILLANCE CATEGORIELLE ===")
print("Modules de reference :", sorted(reference_modules))
print("Modules actuels :", sorted(current_modules))
print("Nouveaux modules :", sorted(new_modules))
print("Modules disparus :", sorted(missing_modules))
print("Decision :", categorical_results["decision"])

# =====================================================
# 7. SCENARIO DE DRIFT SIMULE
# =====================================================

print("\n=== SCENARIO DE DRIFT SIMULE ===")

current_drift = current.copy()

# Réduction artificielle de 60 % des clics
current_drift["total_clicks"] = (
    current_drift["total_clicks"] * 0.4
)

psi_before = calculate_psi(
    reference["total_clicks"],
    current["total_clicks"]
)

psi_drift = calculate_psi(
    reference["total_clicks"],
    current_drift["total_clicks"]
)

if psi_drift < 0.10:
    drift_status = "PASS"

elif psi_drift <= 0.25:
    drift_status = "WARNING"

else:
    drift_status = "FAIL"

print(f"PSI avant simulation : {psi_before:.4f}")
print(f"PSI après simulation : {psi_drift:.4f}")
print(f"Decision du scenario simule : {drift_status}")


# =====================================================
# 8. DECISION GLOBALE DATA DRIFT
# =====================================================

statuses = [
    result["status"]
    for result in psi_results.values()
]

if "FAIL" in statuses:
    drift_decision = "NO-GO"
else:
    drift_decision = "GO"

print("\n=== DECISION GLOBALE DATA DRIFT ===")
print(f"Decision : {drift_decision}")


# =====================================================
# 9. CALCUL DE LA STATISTIQUE KS
# =====================================================

print("\n=== RESULTATS KS PAR VARIABLE ===")

ks_results = {}

for feature in features:

    ks_stat, p_value = ks_2samp(
        reference[feature],
        current[feature]
    )

    ks_results[feature] = {
        "ks_statistic": round(float(ks_stat), 4),
        "p_value": float(p_value)
    }

    print(
        f"{feature:25s} : "
        f"KS = {ks_stat:.4f} | "
        f"p-value = {p_value:.6g}"
    )


# =====================================================
# 10. SAUVEGARDE DU RAPPORT JSON
# =====================================================

drift_report = {

    "reference_period": ["2013B", "2013J"],

    "current_period": ["2014B", "2014J"],

    "reference_size": len(reference),

    "current_size": len(current),

    "psi_results": psi_results,

    "ks_results": ks_results,

    "categorical_results": categorical_results,

    "calibration_results": calibration_results,

    "overall_decision": drift_decision,

    "simulated_drift": {
        "feature": "total_clicks",
        "reduction": 0.60,
        "psi_before": round(float(psi_before), 4),
        "psi_after": round(float(psi_drift), 4),
        "decision": drift_status
    }
}

with open(
    "drift_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        drift_report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nRapport sauvegarde dans drift_results.json")
