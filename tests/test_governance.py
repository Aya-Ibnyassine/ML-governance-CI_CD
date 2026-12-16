import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from governance.decision_engine import evaluate_candidate


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_DIR = ROOT / "candidates"
MODEL_CARD = ROOT / "model_card.md"


def test_all_candidate_json_files_are_valid():
    """Vérifie que tous les fichiers JSON des candidats sont lisibles."""
    json_files = list(CANDIDATES_DIR.glob("candidate_*/**/*.json"))

    assert json_files, "Aucun fichier JSON trouvé dans candidates/"

    for file_path in json_files:
        with file_path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)

        assert isinstance(data, dict), f"{file_path} ne contient pas un objet JSON"


@pytest.mark.parametrize(
    "candidate, expected",
    [
        ("candidate_A", "NO-GO"),
        ("candidate_B", "NO-GO"),
        ("candidate_C", "GO"),
    ],
)
def test_candidate_final_go_no_go(candidate, expected):
    """Vérifie la décision finale de gouvernance de chaque candidat."""
    result = evaluate_candidate(
        candidate,
        candidates_dir=CANDIDATES_DIR,
        model_card_path=MODEL_CARD,
    )

    assert result["final_decision"] == expected


def test_candidate_C_passes_performance_fairness_and_drift():
    """Le candidat C doit satisfaire les trois contrôles."""
    result = evaluate_candidate(
        "candidate_C",
        candidates_dir=CANDIDATES_DIR,
        model_card_path=MODEL_CARD,
    )

    assert result["checks"]["performance"] == "GO"
    assert result["checks"]["fairness"] == "GO"
    assert result["checks"]["drift"] == "GO"


def test_candidate_A_fails_fairness():
    """Le candidat A doit être bloqué par le contrôle d'équité."""
    result = evaluate_candidate(
        "candidate_A",
        candidates_dir=CANDIDATES_DIR,
        model_card_path=MODEL_CARD,
    )

    assert result["checks"]["fairness"] == "FAIL"


def test_candidate_B_fails_drift():
    """Le candidat B doit être bloqué par le contrôle de dérive."""
    result = evaluate_candidate(
        "candidate_B",
        candidates_dir=CANDIDATES_DIR,
        model_card_path=MODEL_CARD,
    )

    assert result["checks"]["drift"] == "FAIL"