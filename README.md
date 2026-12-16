# ML Governance & CI/CD — Prédiction du retrait étudiant sur 28 jours (OULAD)

Ce projet met en place un pipeline de gouvernance ML permettant d'évaluer des modèles candidats avant toute promotion en production à partir du dataset **OULAD (Open University Learning Analytics Dataset)**. L'objectif métier est de prédire le risque de retrait d'un étudiant sur la base des informations disponibles durant ses **28 premiers jours**.

## 1. Périmètre et gouvernance

Quatre dimensions sont contrôlées avant validation :
1. **Performance du modèle** (`PR-AUC >= 0,30`, `Recall >= 0,55`, `Precision >= 0,25`).
2. **Data Drift** (comparaison des cohortes `2013B`/`2013J` vs `2014B`/`2014J`, seuils PSI `< 0,10` PASS, `0,10–0,25` WARNING, `> 0,25` FAIL, et surveillance catégorielle de `code_module`).
3. **Fairness** (attribut sensible `gender`, écarts maximaux `<= 0,10` sur *Selection Rate*, *True Positive Rate* et *False Positive Rate*).
4. **Complétude de la Model Card** (`model_card.md` et son validateur automatique).

### Règle de décision GO / NO-GO
- **Performance FAIL** → `NO-GO`
- **Fairness FAIL** → `NO-GO`
- **Drift FAIL** → `NO-GO`
- **Model Card incomplète** → `NO-GO`
- **Tous les contrôles obligatoires conformes** → `GO`

Pour le drift catégoriel, la distinction entre `ALERT` et `FAIL` est conservée : une alerte ne devient non bloquante qu'après une revue documentée conforme à la politique du projet.

---

## 2. Résultats des modèles candidats

Les rapports JSON existants dans `candidates/` sont utilisés en **lecture seule** (ne pas les modifier ni les écraser) :

| Contrôle | Candidate A | Candidate B | Candidate C |
|---|---:|---:|---:|
| Performance | GO | GO | GO |
| Fairness | FAIL | FAIL | PASS |
| Drift | GO | NO-GO | GO |
| Décision attendue | **NO-GO** | **NO-GO** | **GO** |

- **Candidate A** : rejeté pour non-conformité **Fairness** (écarts supérieurs au seuil de `0,10`).
- **Candidate B** : rejeté pour **Drift** (`NO-GO`, issu d'un **stress test simulé** réduisant `total_clicks` de 60 % et faisant passer le PSI de `0,0144` à `0,8109`) ainsi que **Fairness** (`FAIL`, reprenant l'évaluation de Candidate A sans nouvelle évaluation indépendante).
- **Candidate C** : candidat retenu (`GO`) avec `ThresholdOptimizer` (`Equalized Odds`, objectif `balanced_accuracy_score`) et alerte catégorielle sur `code_module` (`CCC`) examinée et déclarée non bloquante. **Note importante** : pour Candidate C, la `PR-AUC` est calculée à partir des probabilités du modèle de base, tandis que les autres métriques de performance et de fairness reposent sur les prédictions post-traitées par `ThresholdOptimizer`.

---

## 3. Structure du dépôt

```text
ML_Governance_CICD/
├── .github/workflows/       # Pipeline CI/CD GitHub Actions
├── candidates/
│   ├── candidate_A/         # metrics.json, fairness_results.json, drift_results.json
│   ├── candidate_B/         # metrics.json, fairness_results.json, drift_results.json
│   └── candidate_C/         # metrics.json, fairness_results.json, drift_results.json
├── data/
│   └── final_dataset.csv    # 27 528 observations éligibles (5 118 retraits / 22 410 sans retrait)
├── src/
│   ├── data_prep/           # Préparation et contrôles des données OULAD
│   ├── training/            # Entraînement et comparaison des modèles (StratifiedGroupKFold, 5 plis, id_student)
│   ├── monitoring/          # Contrôles performance, fairness et drift
│   └── governance/          # Moteur de décision GO / NO-GO et journalisation MLflow
├── app.py                   # Interface Streamlit 
├── tests/                   # Tests automatisés pytest
├── model_card.md            # Documentation complète du modèle retenu et des contrôles
├── requirements.txt         # Dépendances Python
└── README.md
```

---

## 4. Installation et exécution

### 1. Créer l'environnement virtuel et installer les dépendances
```bash
python -m venv .venv
# Windows PowerShell :
.\.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Lancer le moteur de décision GO / NO-GO
```bash
python -m src.governance.decision_engine
```
### 3. Lancer le tableau de bord (Streamlit)
Pour visualiser les résultats des contrôles de gouvernance et les décisions GO / NO-GO des trois candidats :
python -m streamlit run app.py
Le navigateur ouvre automatiquement le tableau de bord (généralement à l'adresse http://localhost:8501).

L'interface permet de :
- Exécuter les contrôles de gouvernance pour les trois candidats.
- Visualiser les résultats Performance, Fairness, Data Drift et Model Card.
- Consulter les motifs de blocage des candidats non conformes.
- Identifier automatiquement le candidat retenu pour la promotion.
  
Résultat attendu : Candidate A et Candidate B sont rejetés (NO-GO), tandis que Candidate C est retenu (GO).
### 4. Enregistrer les résultats dans MLflow et ouvrir l'interface
```bash
python -m src.governance.log_mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Ouvrir ensuite `http://127.0.0.1:5000` et sélectionner l'expérience **`OULAD_28d_Dropout_Governance`**.

### 5. Lancer les tests unitaires et d'intégration (`pytest`)
```bash
pytest
```

---

## 5. Répartition du travail

- **Partie ML & Monitoring** : préparation d'OULAD (`StratifiedGroupKFold` sur `id_student`), entraînement/comparaison des modèles, contrôles de performance, fairness et drift, génération des 9 rapports JSON.
- **Partie Gouvernance, Décision & MLflow** : moteur de décision `GO / NO-GO` et journalisation des expériences, paramètres, métriques, statuts et décisions dans MLflow.
- **Partie Model Card, Tests & CI/CD** :
  - **Model Card (`model_card.md`)** : documentation du modèle retenu (Candidate C), de son utilisation prévue, des données, de ses performances, de son équité (*Fairness*), de la dérive des données (*Data Drift*), de ses limites et de la décision de gouvernance.
  - **Validateur automatique (`src/model_card_validator.py`)** : vérification de l'existence de la Model Card, de la présence des 11 sections obligatoires et des informations essentielles. Le validateur retourne un code de sortie `0` si la documentation est conforme et `1` en cas de non-conformité.
  - **Tests automatisés (`tests/`)** : utilisation de `pytest` pour vérifier la présence et la complétude de la Model Card ainsi que les règles de gouvernance et les décisions GO / NO-GO.
  - **Intégration continue (GitHub Actions)** : workflow `.github/workflows/ci.yml` qui installe les dépendances, exécute le validateur et lance les tests automatiquement lors des événements Git configurés. Une erreur dans ces vérifications fait échouer le workflow et empêche la validation de cette étape CI.
