import json

path = "candidates/candidate_C/drift_results.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

data.pop("simulated_drift", None)

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("Scenario simule retire de Candidate C.")
