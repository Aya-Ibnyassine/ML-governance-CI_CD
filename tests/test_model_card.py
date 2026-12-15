
from pathlib import Path

# Chemin vers la Model Card, située à la racine du projet
MODEL_CARD_PATH = Path(__file__).resolve().parent.parent / "model_card.md"


def read_model_card():
    """Lire le contenu de la Model Card."""
    assert MODEL_CARD_PATH.exists(), "Le fichier model_card.md est introuvable."

    content = MODEL_CARD_PATH.read_text(encoding="utf-8")
    assert content.strip(), "La Model Card est vide."

    return content


def test_model_card_exists():
    """Vérifier que le fichier Model Card existe."""
    assert MODEL_CARD_PATH.exists()


def test_model_card_not_empty():
    """Vérifier que la Model Card contient du texte."""
    content = read_model_card()
    assert len(content.strip()) > 0


def test_model_card_required_sections():
    """Vérifier la présence des sections obligatoires."""
    content = read_model_card()

    required_sections = [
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

    for section in required_sections:
        assert section.lower() in content.lower(), (
            f"Section obligatoire manquante : {section}"
        )


def test_model_card_candidate_c_approved():
    """Vérifier que Candidate C est bien le modèle approuvé."""
    content = read_model_card().lower()

    assert "candidate c" in content
    assert "go" in content


def test_model_card_contains_performance_metrics():
    """Vérifier la présence des trois indicateurs de performance."""
    content = read_model_card().lower()

    required_metrics = ["pr-auc", "recall", "precision"]

    for metric in required_metrics:
        assert metric in content, f"Indicateur manquant : {metric}"


def test_model_card_contains_fairness_information():
    """Vérifier la présence des indicateurs d'équité."""
    content = read_model_card().lower()

    required_metrics = ["selection rate", "tpr", "fpr", "gender"]

    for metric in required_metrics:
        assert metric in content, f"Information d'équité manquante : {metric}"


def test_model_card_contains_drift_information():
    """Vérifier la présence des informations de surveillance du drift."""
    content = read_model_card().lower()

    required_terms = ["psi", "total_clicks", "2013b", "2014b"]

    for term in required_terms:
        assert term in content, f"Information de drift manquante : {term}"
