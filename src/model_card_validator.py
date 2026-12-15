
from pathlib import Path
import sys


# Chemin de la Model Card à la racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CARD_PATH = PROJECT_ROOT / "model_card.md"


# Sections obligatoires de la Model Card
REQUIRED_SECTIONS = [
    "Identification du modèle",
    "Objectif et utilisation prévue",
    "Description du jeu de données",
    "Architecture du modèle",
    "Méthodologie d'évaluation",
    "Résultats de performance",
    "Évaluation de l'équité",
    "Surveillance de la dérive des données",
    "Limites et risques du modèle",
    "Décision de gouvernance",
    "Maintenance et surveillance continue",
]


# Informations importantes à vérifier
REQUIRED_TERMS = [
    "Candidate C",
    "27 528",
    "PR-AUC",
    "Recall",
    "Precision",
    "ThresholdOptimizer",
    "gender",
    "PSI",
    "GO",
]


def validate_model_card():
    """Vérifier automatiquement la complétude de la Model Card."""

    print("\n=== VALIDATION DE LA MODEL CARD ===\n")

    # 1. Vérifier l'existence du fichier
    if not MODEL_CARD_PATH.exists():
        print("[ECHEC] Le fichier model_card.md est introuvable.")
        return False

    content = MODEL_CARD_PATH.read_text(encoding="utf-8")

    # 2. Vérifier que le fichier n'est pas vide
    if not content.strip():
        print("[ECHEC] La Model Card est vide.")
        return False

    content_lower = content.lower()
    errors = []

    # 3. Vérifier les sections obligatoires
    print("--- Vérification des sections ---")

    for section in REQUIRED_SECTIONS:
        if section.lower() in content_lower:
            print(f"[OK] {section}")
        else:
            print(f"[ECHEC] Section manquante : {section}")
            errors.append(f"Section manquante : {section}")

    # 4. Vérifier les informations essentielles
    print("\n--- Vérification des informations essentielles ---")

    for term in REQUIRED_TERMS:
        if term.lower() in content_lower:
            print(f"[OK] {term}")
        else:
            print(f"[ECHEC] Information manquante : {term}")
            errors.append(f"Information manquante : {term}")

    # 5. Résultat final
    print("\n--- Résultat final ---")

    if errors:
        print(f"NO-GO : {len(errors)} problème(s) détecté(s).")
        return False

    print("GO : La Model Card est complète selon les règles définies.")
    return True


if __name__ == "__main__":
    success = validate_model_card()
    sys.exit(0 if success else 1)
