
from pathlib import Path
import sys

import streamlit as st

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.governance.decision_engine import evaluate_all_candidates


# Configuration de la page
st.set_page_config(
    page_title="ML Governance Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ ML Governance Dashboard")
st.subheader("Pipeline de gouvernance des modèles de Machine Learning")

st.markdown(
    """
    Cette interface évalue les candidats selon quatre contrôles :
    **Performance, Fairness, Data Drift et Model Card**.
    """
)

st.divider()


# Lancement de l'évaluation
if st.button("▶️ Exécuter les contrôles de gouvernance", type="primary"):

    try:
        with st.spinner("Évaluation des candidats en cours..."):
            summary = evaluate_all_candidates()

        st.session_state["summary"] = summary
        st.success("Évaluation terminée !")

    except Exception as exc:
        st.error(f"Erreur pendant l'évaluation : {exc}")


# Affichage des résultats
if "summary" in st.session_state:

    summary = st.session_state["summary"]
    results = summary["results"]

    st.header("Résultats des candidats")

    columns = st.columns(len(results))

    status_labels = {
        "GO": "🟢 GO",
        "FAIL": "🔴 FAIL",
        "NO-GO": "🔴 NO-GO"
    }

    for column, result in zip(columns, results):

        with column:
            st.subheader(result["candidate"])

            if result["final_decision"] == "GO":
                st.success("GO — Candidat accepté")
            else:
                st.error("NO-GO — Promotion bloquée")

            st.markdown("**Résultats des contrôles**")

            for check, status in result["checks"].items():
                st.write(
                    f"**{check.replace('_', ' ').title()} :** "
                    f"{status_labels.get(status, status)}"
                )

            if result["blockers"]:
                st.markdown("**Motifs de blocage :**")
                for blocker in result["blockers"]:
                    st.warning(blocker)
            else:
                st.success("Aucun blocage détecté.")

    st.divider()

    # Décision finale
    st.header("Décision de gouvernance")

    selected = summary["selected_candidate"]

    if selected:
        st.success(f"🏆 Candidat retenu : {selected}")
    else:
        st.error("Aucun candidat ne satisfait tous les contrôles.")

    # Tableau récapitulatif
    st.subheader("Synthèse")

    table_data = []

    for result in results:
        row = {
            "Candidat": result["candidate"],
            "Performance": result["checks"]["performance"],
            "Fairness": result["checks"]["fairness"],
            "Drift": result["checks"]["drift"],
            "Model Card": result["checks"]["model_card"],
            "Décision": result["final_decision"],
        }
        table_data.append(row)

    st.dataframe(table_data, use_container_width=True, hide_index=True)

    # Détails complémentaires
    with st.expander("Voir les détails techniques"):
        for result in results:
            st.markdown(f"### {result['candidate']}")
            st.write("Modèle :", result["model"])
            st.write("Scénario :", result["scenario_type"])
            st.write("Motifs :", result["reasons"])
            st.write("Blocages :", result["blockers"])

else:
    st.info(
        "Clique sur « Exécuter les contrôles de gouvernance » "
        "pour lancer l'évaluation des trois candidats."
    )

st.divider()
st.caption("Projet académique — ML Governance CI/CD | OULAD")
