# Fiche descriptive du modèle (Model Card) – Candidate C

## 1. Identification du modèle

- **Nom du modèle :** Candidate C
- **Type de modèle :** Régression logistique avec post-traitement d'équité
- **Version :** Candidate C – Projet 6
- **Statut :** GO – Approuvé pour la promotion
- **Projet :** Barrière de gouvernance dans un pipeline CI/CD
- **Jeu de données :** Open University Learning Analytics Dataset (OULAD)

Candidate C est le modèle retenu, car il respecte les exigences de gouvernance du projet en matière de performance, d'équité et de dérive des données.

## 2. Objectif et utilisation prévue

### Objectif principal

Le modèle a pour objectif de prédire le risque d'abandon des étudiants à partir des informations collectées pendant les 28 premiers jours du cours.

Il permet d'identifier précocement les étudiants susceptibles d'abandonner afin de faciliter la mise en place d'un accompagnement pédagogique adapté.

L'usage de ce modèle est limité à l'aide à la décision et à l'identification précoce des étudiants nécessitant un accompagnement. Il ne doit pas être utilisé comme seul critère pour prendre une décision administrative ou académique défavorable.

### Utilisateurs concernés

- Les équipes d'accompagnement pédagogique.
- Les établissements d'enseignement.
- Les équipes de science des données et de machine learning.

### Utilisations non autorisées

Les prédictions du modèle ne doivent pas être utilisées comme unique fondement pour :

- Prendre des décisions disciplinaires.
- Exclure ou refuser un étudiant.
- Prendre des décisions défavorables affectant les droits académiques d'un étudiant.

Le modèle doit soutenir la prise de décision humaine et non la remplacer.

## 3. Description du jeu de données

Le modèle utilise le jeu de données OULAD.

- **Nombre total d'observations :** 27 528
- **Nombre de cas d'abandon :** 5 118 (18,59 %)
- **Nombre de cas sans abandon :** 22 410 (81,41 %)

La prédiction utilise uniquement les informations disponibles pendant les 28 premiers jours.

Les informations futures ont été exclues afin de réduire le risque de fuite de données (*data leakage*).

### Variables d'entrée

Le modèle utilise les variables suivantes :

- `code_module`
- `num_of_prev_attempts`
- `studied_credits`
- `date_registration`
- `total_clicks`
- `active_days`
- `active_resources`

La variable cible est `target`, qui indique si un étudiant abandonne ou non.

## 4. Architecture du modèle

Candidate C utilise une régression logistique associée à une étape de post-traitement destinée à améliorer l'équité.

### Prétraitement des données

- Les variables numériques sont standardisées avec `StandardScaler`.
- La variable catégorielle `code_module` est encodée avec `OneHotEncoder(handle_unknown="ignore")`.

### Modèle de base

- **Algorithme :** Régression logistique (*Logistic Regression*)
- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=42`

### Post-traitement de l'équité

Candidate C utilise l'outil `ThresholdOptimizer` de la bibliothèque Fairlearn.

- **Contrainte :** `equalized_odds`
- **Objectif :** `balanced_accuracy_score`
- **Méthode de prédiction :** `predict_proba`
- **Attribut sensible :** `gender` (genre)

Cette étape vise à réduire les différences entre les groupes de genre concernant les taux d'erreurs du modèle.

## 5. Méthodologie d'évaluation

Le modèle a été évalué avec une validation croisée stratifiée en cinq groupes (*5-fold Stratified Group Cross-Validation*).

- **Méthode :** `StratifiedGroupKFold`
- **Nombre de plis :** 5
- **Mélange des données :** activé (`shuffle=True`)
- **Graine aléatoire :** 42
- **Variable de regroupement :** `id_student`

Le regroupement par étudiant permet d'éviter que les observations d'un même étudiant soient présentes à la fois dans les données d'entraînement et de validation.

## 6. Résultats de performance

Candidate C a obtenu les résultats moyens suivants :

| Indicateur | Résultat | Seuil minimal | Décision |
|---|---:|---:|---|
| PR-AUC | 0,3135 | 0,30 | PASS |
| Recall (Rappel) | 0,5995 | 0,55 | PASS |
| Precision (Précision) | 0,2706 | 0,25 | PASS |

### Variabilité entre les plis

| Indicateur | Écart-type |
|---|---:|
| PR-AUC | 0,0126 |
| Recall | 0,0584 |
| Precision | 0,0197 |

Les trois indicateurs de performance respectent les seuils minimaux définis dans le projet.

**Décision de performance : GO**

**Remarque importante sur l'évaluation :** la PR-AUC est calculée à partir des probabilités du modèle de base. Le rappel et la précision sont calculés à partir des prédictions produites après le post-traitement `ThresholdOptimizer`.

## 7. Évaluation de l'équité (Fairness)

L'attribut sensible surveillé est le genre (`gender`).

L'évaluation de l'équité repose sur trois indicateurs :

- **Selection Rate :** taux de sélection.
- **True Positive Rate (TPR) :** taux de vrais positifs.
- **False Positive Rate (FPR) :** taux de faux positifs.

L'écart maximal autorisé entre les groupes est fixé à 0,10.

### Résultats par groupe

| Indicateur | Femmes (F) | Hommes (M) |
|---|---:|---:|
| Taux de sélection | 0,4161 | 0,4167 |
| Taux de vrais positifs (TPR) | 0,6086 | 0,5929 |
| Taux de faux positifs (FPR) | 0,3758 | 0,3737 |

### Écarts d'équité

| Indicateur | Écart mesuré | Seuil maximal | Décision |
|---|---:|---:|---|
| Taux de sélection | 0,0006 | 0,10 | PASS |
| TPR | 0,0157 | 0,10 | PASS |
| FPR | 0,0021 | 0,10 | PASS |

Tous les écarts mesurés sont inférieurs au seuil maximal autorisé.

**Décision d'équité : PASS**

## 8. Surveillance de la dérive des données (Data Drift)

La surveillance compare deux périodes de référence avec deux périodes actuelles.

- **Périodes de référence :** 2013B et 2013J
- **Périodes actuelles :** 2014B et 2014J

Les variables numériques surveillées sont :

- `total_clicks`
- `active_days`
- `active_resources`
- `date_registration`
- `studied_credits`
- `num_of_prev_attempts`

### Seuils PSI

| Valeur PSI | Interprétation |
|---|---|
| PSI < 0,10 | PASS |
| 0,10 ≤ PSI ≤ 0,25 | WARNING |
| PSI > 0,25 | FAIL |

### Résultats de la dérive numérique

| Variable | PSI | Décision |
|---|---:|---|
| total_clicks | 0,0144 | PASS |
| active_days | 0,0274 | PASS |
| active_resources | 0,0932 | PASS |
| date_registration | 0,0446 | PASS |
| studied_credits | 0,0528 | PASS |
| num_of_prev_attempts | 0,0030 | PASS |

Toutes les variables numériques restent sous le seuil PSI de 0,10.

### Surveillance de la variable catégorielle

La catégorie `CCC` a généré une alerte lors de la surveillance catégorielle.

Après vérification, cette alerte a été considérée comme non bloquante pour les raisons suivantes :

- La catégorie `CCC` est déjà présente dans les données d'entraînement.
- Le prétraitement utilise `OneHotEncoder(handle_unknown="ignore")`.
- L'alerte a été interprétée comme un changement de composition de la population et non comme l'apparition d'une catégorie inconnue.

Cette décision concerne uniquement l'alerte `CCC` examinée. Elle ne signifie pas que toutes les alertes catégorielles sont automatiquement non bloquantes.

**Décision de surveillance de la dérive : GO**

## 9. Limites et risques du modèle

- Le modèle a été évalué à partir de données historiques OULAD.
- Les résultats peuvent varier lorsqu'il est appliqué à d'autres établissements ou populations étudiantes.
- L'équité a été évaluée selon le genre et ne garantit pas l'absence de biais pour tous les groupes d'étudiants.
- Le modèle peut produire des faux positifs et des faux négatifs.
- Les changements dans le comportement des étudiants ou dans l'organisation des cours peuvent affecter ses performances.
- Une vérification humaine est nécessaire avant toute décision fondée sur les prédictions.

Le modèle doit faire l'objet d'une surveillance régulière après son déploiement.

## 10. Décision de gouvernance

Trois candidats ont été évalués dans le cadre du processus de gouvernance.

| Contrôle de gouvernance | Candidate A | Candidate B | Candidate C |
|---|---|---|---|
| Performance | GO | GO | GO |
| Équité (Fairness) | FAIL | Non recalculée indépendamment | PASS |
| Dérive (Drift) | GO | NO-GO | GO |
| Décision finale | NO-GO | NO-GO | GO |

### Justification des décisions

**Candidate A :** rejeté, car ses écarts d'équité dépassent le seuil autorisé.

**Candidate B :** rejeté, car son test de résistance simulé a produit une valeur PSI élevée pour `total_clicks` (0,8109). Ce test correspond à une réduction artificielle de 60 % de `total_clicks` et non à une dérive réellement observée en production. Les résultats d'équité de Candidate B ont été repris de Candidate A et n'ont pas été recalculés indépendamment.

**Candidate C :** accepté, car il respecte les exigences de performance, d'équité et de surveillance de la dérive définies dans le projet.

### Décision finale

**Candidate C – GO**

Candidate C est le seul candidat approuvé pour la promotion selon le processus de gouvernance du projet.

## 11. Maintenance et surveillance continue

Après sa promotion, le modèle doit être surveillé régulièrement.

Le processus de surveillance doit inclure :

- Le suivi des performances.
- Le suivi de l'équité entre les groupes de genre.
- La surveillance de la dérive des variables numériques et catégorielles.
- La mise à jour de la Model Card lorsque le modèle ou les résultats d'évaluation changent.

Si une exigence de gouvernance n'est plus respectée, le pipeline CI/CD doit bloquer la promotion du modèle jusqu'à ce que le problème soit examiné et corrigé.