import json

path = "candidates/candidate_C/drift_results.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

data["numeric_psi_decision"] = "GO"
data["categorical_decision"] = "ALERT"
data["categorical_review"] = {
    "category": "CCC",
    "present_in_training_data": True,
    "encoder": "OneHotEncoder(handle_unknown='ignore')",
    "blocking": False,
    "justification": "CCC est présente dans les données d'entrainement. L'alerte indique un changement de composition entre les périodes, mais ne correspond pas à une catégorie inconnue du modèle."
}
data["overall_decision"] = "GO"

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("Decision Drift de Candidate C :", data["overall_decision"])
print("Alerte categorielle conservee :", data["categorical_decision"])
