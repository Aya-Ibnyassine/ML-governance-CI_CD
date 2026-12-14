from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow

from src.governance.decision_engine import evaluate_all_candidates


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def log_governance_to_mlflow(
    experiment_name: str = "OULAD_28d_Dropout_Governance",
    tracking_uri: str | None = None,
    candidates_dir: Path = Path("candidates"),
    model_card_path: Path = Path("model_card.md"),
) -> dict[str, Any]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    summary = evaluate_all_candidates(
        candidates_dir=candidates_dir,
        model_card_path=model_card_path,
    )
    selected_candidate = summary["selected_candidate"]

    for item in summary["results"]:
        cand_name = item["candidate"]
        metrics = item["raw"]["metrics"]
        fairness = item["raw"]["fairness"]
        drift = item["raw"]["drift"]
        checks = item["checks"]
        is_selected = cand_name == selected_candidate

        with mlflow.start_run(run_name=cand_name):
            # Paramètres & contexte
            mlflow.log_params(
                {
                    "candidate": cand_name,
                    "model": str(metrics.get("model", "")),
                    "dataset": str(metrics.get("dataset", "data/final_dataset.csv")),
                    "validation": str(metrics.get("validation", "")),
                    "fairness_method": str(fairness.get("method", "baseline")),
                    "fairness_constraint": str(fairness.get("constraint", "")),
                    "sensitive_feature": str(fairness.get("sensitive_feature", "gender")),
                    "scenario_type": str(item.get("scenario_type", "")),
                    "categorical_decision": str(drift.get("categorical_decision", "")),
                    "check_performance": checks["performance"],
                    "check_fairness": checks["fairness"],
                    "check_drift": checks["drift"],
                    "check_model_card": checks["model_card"],
                    "final_decision": item["final_decision"],
                    "selected_for_promotion": str(is_selected),
                }
            )

            # Métriques de performance
            numeric_metrics: dict[str, float] = {}
            for key in (
                "pr_auc",
                "recall",
                "precision",
                "pr_auc_std",
                "recall_std",
                "precision_std",
            ):
                val = _safe_float(metrics.get(key))
                if val is not None:
                    numeric_metrics[key] = val

            perf_mean = fairness.get("performance_mean") or {}
            for k, v in perf_mean.items():
                fval = _safe_float(v)
                if fval is not None:
                    numeric_metrics[f"fairness_eval_{k}"] = fval

            # Métriques de fairness (écarts)
            gaps = fairness.get("gaps") or {}
            for k, v in gaps.items():
                fval = _safe_float(v)
                if fval is not None:
                    numeric_metrics[f"fairness_gap_{k}"] = fval

            # Métriques PSI drift numérique
            psi_results = drift.get("psi_results") or {}
            for feat, info in psi_results.items():
                if isinstance(info, dict):
                    psi_val = _safe_float(info.get("psi"))
                    if psi_val is not None:
                        numeric_metrics[f"psi_{feat}"] = psi_val

            # Décision numérique pratique pour comparaison rapide (1 = GO, 0 = NO-GO)
            numeric_metrics["decision_go"] = 1.0 if item["final_decision"] == "GO" else 0.0
            numeric_metrics["is_selected_candidate"] = 1.0 if is_selected else 0.0

            mlflow.log_metrics(numeric_metrics)

            # Tags de traçabilité et justification
            mlflow.set_tags(
                {
                    "candidate_role": "SELECTED_CANDIDATE" if is_selected else "REJECTED_CANDIDATE",
                    "decision_justification": " ; ".join(item["reasons"] + item["blockers"]),
                    "metric_note": str(fairness.get("note", "")),
                }
            )

    return summary


if __name__ == "__main__":
    res = log_governance_to_mlflow()
    print("Logging MLflow terminé. Candidat retenu :", res["selected_candidate"])