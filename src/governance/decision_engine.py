from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PERFORMANCE_THRESHOLDS = {
    "pr_auc": 0.30,
    "recall": 0.55,
    "precision": 0.25,
}
MAX_FAIRNESS_GAP = 0.10


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def _check_model_card(model_card_path: Path = Path("model_card.md")) -> tuple[bool, str]:
    """Vérifie la complétude de la Model Card (utilise validate_model_card si présent)."""
    try:
        from validate_model_card import is_model_card_valid  # type: ignore

        ok, missing = is_model_card_valid(str(model_card_path))
        if ok:
            return True, "Model Card valide"
        return False, f"Model Card incomplète : {', '.join(missing)}"
    except ImportError:
        if not model_card_path.exists():
            return False, "Model Card absente (model_card.md)"
        content = model_card_path.read_text(encoding="utf-8").strip()
        required_keywords = [
            "modèle",
            "dataset",
            "validation",
            "performance",
            "fairness",
            "drift",
            "limite",
            "usage",
        ]
        lower_content = content.lower()
        missing_kw = [kw for kw in required_keywords if kw not in lower_content]
        if not content or missing_kw:
            return False, f"Model Card incomplète (éléments manquants : {missing_kw})"
        return True, "Model Card vérifiée (contrôle de base)"


def evaluate_candidate(
    candidate_name: str,
    candidates_dir: Path = Path("candidates"),
    model_card_path: Path = Path("model_card.md"),
) -> dict[str, Any]:
    """Évalue un candidat en lecture seule et produit une décision GO / NO-GO."""
    c_dir = candidates_dir / candidate_name
    metrics = _load_json(c_dir / "metrics.json")
    fairness = _load_json(c_dir / "fairness_results.json")
    drift = _load_json(c_dir / "drift_results.json")

    reasons: list[str] = []
    blockers: list[str] = []

    # 1. Performance
    perf_status = "GO"
    for metric_key, threshold in PERFORMANCE_THRESHOLDS.items():
        val = metrics.get(metric_key)
        if val is None or float(val) < threshold:
            perf_status = "FAIL"
            blockers.append(
                f"Performance {metric_key}={val} < seuil {threshold}"
            )
    if perf_status == "GO":
        reasons.append("Performance conforme aux seuils minimaux")

    # 2. Fairness
    fairness_overall = str(fairness.get("overall_decision", "")).upper()
    gaps = fairness.get("gaps") or {}
    max_gap_exceeded = [
        f"{k}={v} > {MAX_FAIRNESS_GAP}"
        for k, v in gaps.items()
        if v is not None and float(v) > MAX_FAIRNESS_GAP
    ]
    if fairness_overall in {"FAIL", "NO-GO"} or max_gap_exceeded:
        fairness_status = "FAIL"
        detail = ", ".join(max_gap_exceeded) if max_gap_exceeded else fairness_overall
        blockers.append(f"Fairness non conforme ({detail})")
    else:
        fairness_status = "GO"
        reasons.append("Fairness conforme (écarts <= 0.10)")

    # 3. Data Drift (numérique + catégoriel + stress test éventuel)
    drift_overall = str(drift.get("overall_decision", "")).upper()
    cat_decision = str(drift.get("categorical_decision", "")).upper()
    cat_review = drift.get("categorical_review") or {}
    cat_blocking = bool(cat_review.get("blocking", True))
    scenario_type = drift.get("scenario_type", "observed_distribution_comparison")
    stress_test = drift.get("stress_test")

    if drift_overall in {"FAIL", "NO-GO"}:
        drift_status = "FAIL"
        tag = " (stress test simulé)" if scenario_type != "observed_distribution_comparison" or stress_test else ""
        blockers.append(f"Drift en échec{tag} (overall_decision={drift_overall})")
    elif cat_decision == "FAIL":
        drift_status = "FAIL"
        blockers.append("Drift catégoriel en FAIL")
    elif cat_decision == "ALERT":
        if not cat_blocking and cat_review:
            drift_status = "GO"
            reasons.append(
                f"Drift catégoriel en ALERT revu et non bloquant ({cat_review.get('category', 'catégorie')})"
            )
        else:
            drift_status = "FAIL"
            blockers.append("Drift catégoriel en ALERT sans revue non bloquante valide")
    else:
        drift_status = "GO"
        reasons.append("Drift conforme")

    # 4. Model Card
    mc_ok, mc_msg = _check_model_card(model_card_path)
    model_card_status = "GO" if mc_ok else "FAIL"
    if not mc_ok:
        blockers.append(mc_msg)
    else:
        reasons.append(mc_msg)

    final_decision = "GO" if not blockers else "NO-GO"

    return {
        "candidate": candidate_name,
        "model": metrics.get("model", "unknown"),
        "scenario_type": scenario_type,
        "checks": {
            "performance": perf_status,
            "fairness": fairness_status,
            "drift": drift_status,
            "model_card": model_card_status,
        },
        "final_decision": final_decision,
        "reasons": reasons,
        "blockers": blockers,
        "raw": {
            "metrics": metrics,
            "fairness": fairness,
            "drift": drift,
        },
    }


def evaluate_all_candidates(
    candidates: tuple[str, ...] = ("candidate_A", "candidate_B", "candidate_C"),
    candidates_dir: Path = Path("candidates"),
    model_card_path: Path = Path("model_card.md"),
) -> dict[str, Any]:
    results = [
        evaluate_candidate(name, candidates_dir, model_card_path)
        for name in candidates
    ]
    selected = [r["candidate"] for r in results if r["final_decision"] == "GO"]
    return {
        "results": results,
        "selected_candidate": selected[0] if len(selected) == 1 else None,
        "all_selected_candidates": selected,
    }


if __name__ == "__main__":
    summary = evaluate_all_candidates()
    for item in summary["results"]:
        print(
            f"{item['candidate']} -> {item['final_decision']} | "
            f"checks={item['checks']} | blockers={item['blockers']}"
        )
    print(f"Candidat retenu : {summary['selected_candidate']}")