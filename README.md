# Détection de fraude bancaire sur Databricks

Pipeline de bout en bout sur **Databricks** (serverless, Unity Catalog) pour détecter les transactions frauduleuses par carte bancaire :
architecture **Medallion** (Bronze → Silver → Gold) en PySpark, indicateurs comportementaux par **fenêtres glissantes**, détection
d'anomalies (**règles Z-Score / IQR**, **Isolation Forest**, **XGBoost** réglés par **Optuna**) suivie dans **MLflow**, modèle champion
enregistré dans Unity Catalog, tables Gold de scoring et tableau de bord **Power BI** branché en DirectQuery sur le SQL warehouse Databricks.

Projet réalisé dans le cadre du cours Bases de données massives avancées (La Cité, Ottawa), décembre 2026.

**Groupe 3 (jeudi)** : Adel Benhamma · Mouncif Bouchachi · Barnabe Landry Evouna · Yacine-Sid Ahmed Lezoul · Rimy Meziani · Douyeri Lamoussa Sanogo

## Résultats clés (test sur 2020, jamais vu à l'entraînement)

| Méthode | Alertes | Rappel | Précision | PR-AUC |
|---|---|---|---|---|
| Règles Z-Score / IQR | 2,97 % des transactions | 63,3 % | 10,2 % | – |
| Isolation Forest (non supervisé) | 1 % | 56,7 % | 27,1 % | 0,29 |
| **XGBoost (champion)** | 1 % | **92,5 %** | **44,2 %** | **0,89** |

Lecture métier, pour 10 000 paiements de 2020 :

| Décision (niveau de risque) | Paiements | Fraudes | Clients honnêtes |
|---|---|---|---|
| Bloqué (Critique) | 46 | 30 | 16 |
| Vérification client (Élevé) | 48 | 14 | 34 |
| Surveillance sans gêne (Modéré) | 199 | 2,7 | 196 |
| Accepté (Normal) | 9 707 | 1,3 | 9 706 |

Blocage + vérification arrêtent **91,8 % des fraudes** en ne dérangeant que **0,5 % des clients honnêtes**.
Avec 0,48 % de fraudes en 2020, la précision ne peut pas dépasser 48 % quand on alerte 1 % des transactions : XGBoost (44,2 %) en est proche.

## Données

[Credit Card Transactions Fraud Detection (Sparkov)](https://www.kaggle.com/datasets/kartik2112/fraud-detection), Kaggle, kartik2112 :
1 852 394 transactions simulées (2019–2020), 999 cartes, 693 marchands, 0,521 % de fraudes. Les CSV ne sont pas inclus dans ce dépôt.

## Architecture

```
CSV (Volume Unity Catalog)
  └─ 01 Bronze  : bronze_transactions (texte brut + fichier source + date d'ingestion)
      └─ 02 Silver : silver_transactions (typage, nulls, valeurs aberrantes, doublons, catégories normalisées, colonnes nominatives retirées)
          └─ 03 Gold  : transactions_enrichies (fenêtres par carte : vélocité 1 h / 24 h / 7 j, moyenne et écart-type mobiles 30 j,
                        ratio au montant habituel, Z-Score client, lag/lead : délai, changement de catégorie, distance, vitesse)
              └─ 04 Détection : règles Z-Score/IQR, Isolation Forest et XGBoost réglés par Optuna, suivis dans MLflow ;
                                champion choisi sur la validation (oct.–déc. 2019) et enregistré dans Unity Catalog (alias champion)
                  └─ 05 Scoring Gold : transactions_scorees, alertes_fraude_gold, kpi_fraude_quotidien
                      (score 0–100, niveau Critique / Élevé / Modéré / Normal, motif lisible) → tableau de bord Power BI
```

![Schéma de la solution](docs/schema_solution.png)

![Tables Medallion dans Unity Catalog](docs/02_catalog_tables.png)

## Fenêtres glissantes

![Vélocité 1 h, 24 h, 7 jours](docs/04_code_fenetres_velocite.png)

Les fraudes se distinguent surtout par leur montant comparé à l'habitude du client (ratio 5,6 contre 1,0 ; Z-Score 2,9 contre 0,1)
et par l'heure (86 % la nuit contre 30 %). La distance client–commerçant n'aide pas dans ce jeu simulé.

## Suivi MLflow et scoring

![Comparaison des runs finaux dans MLflow](docs/06b_mlflow_compare.png)

![Alertes par niveau et par motif](docs/07_alertes_niveaux_motifs.png)

## Tableau de bord Power BI

Le code vit sur GitHub, Databricks le récupère par un **Git folder**, les notebooks produisent les tables Gold, et
**Power BI Desktop** les lit en **DirectQuery** sur le **SQL warehouse** (schéma `workspace.projet3_fraude`) : le tableau
de bord reflète toujours les dernières tables, sans copie des données.

```
GitHub ──► Databricks (Git folder) ──► notebooks 01 → 05 (Delta, Unity Catalog) ──► SQL warehouse ──► Power BI (DirectQuery)
```

Fichier : `dashbords/Databricks dashbords.pbix` · thème : `theme_fraude.json`.

**Modèle de données : 8 tables, 22 mesures DAX, 5 colonnes calculées**
- 5 tables Databricks en DirectQuery : `transactions_enrichies`, `transactions_scorees`, `alertes_fraude_gold`,
  `kpi_fraude_quotidien`, `seuils_iqr_categorie`.
- `metriques_modele` : table saisie en Power Query (script M `#table`) avec les métriques du test 2020 des 3 méthodes.
- `Calendrier` pour l'axe des dates, `_Mesures` pour regrouper les mesures.
- **22 mesures DAX** utilisées dans les visuels, dont `Fraudes arrêtées`, `Pour 10 000`, `Fraudes pour 10 000`,
  `Honnêtes pour 10 000`, `Nb alertes liste`, `Part fraudes confirmées`, `Nb lignes scorées`, `Taux fraude`,
  et les volumes par couche (`Lignes Bronze`, `Lignes Silver`, `Lignes Gold …`).
- Colonnes calculées : `Realite`, `Prediction`, `Tranche score`, `Decision` (Critique → Bloqué, Élevé → Vérification
  client, Modéré → Surveillance, Normal → Accepté), `Type`.

**5 pages, 52 visuels**, qui suivent le fil de la présentation :

| Page | Contenu |
|---|---|
| 1. Données et problème | Volumes, taux de fraude, fraudes par catégorie et par heure, ce qui distingue une fraude |
| 2. Notre solution | Lignes par couche Medallion, seuils IQR par catégorie, schéma de la solution |
| 3. Performance du modèle | Précision, rappel, F1, PR-AUC, ROC-AUC sur 2020 ; comparaison des 3 méthodes ; distribution du score |
| 4. Alertes et motifs | Alertes par niveau, motif et catégorie ; liste des alertes à traiter en priorité |
| 5. Lecture métier | Décision pour 10 000 paiements, qui est arrêté, alertes et vraies fraudes par jour |

![Page 1 : données et problème](docs/09b_powerbi_p1_donnees.png)

![Page 2 : notre solution](docs/10_powerbi_p2_solution.png)

![Page 3 : performance du modèle](docs/11_powerbi_p3_performance.png)

![Page 4 : alertes et motifs](docs/12_powerbi_p4_alertes.png)

![Page 5 : lecture métier pour 10 000 paiements](docs/13_powerbi_p5_lecture_metier.png)

### Pourquoi l'alerte ?

Chaque alerte reçoit un motif lisible : la première règle vraie dans cet ordre (notebook 05).

| Ordre | Motif | Règle |
|---|---|---|
| 1 | Montant très supérieur à l'habitude | montant ≥ 5 × la moyenne des 30 derniers jours du client |
| 2 | Montant extrême pour la catégorie | montant > seuil IQR de la catégorie (Q3 + 3 × IQR) |
| 3 | Rafale de transactions en 1 h | ≥ 5 transactions de la même carte en 1 h |
| 4 | Déplacement géographique incohérent | vitesse implicite > 900 km/h entre deux achats |
| 5 | Achat de nuit au-dessus de l'habitude | achat de nuit et montant > moyenne 30 jours |
| 6 | Écart fort au profil du client | Z-Score client > 3 |
| 7 | Changement brusque de catégorie | nouvelle catégorie moins d'1 h après l'achat précédent |
| – | Combinaison d'indicateurs atypiques | aucune règle seule, c'est le modèle qui alerte |

Fiabilité : « Rafale en 1 h » est rare (45 alertes) mais fiable à 93 % ; les motifs liés au montant comptent 23 à 25 %
de vraies fraudes ; « Combinaison d'indicateurs atypiques » est le plus fréquent mais le moins sûr (7 %).

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `notebooks/00_config.py` | Paramètres communs (catalogue, schéma, graine, variables du modèle) |
| `notebooks/01_bronze_ingestion.py` | Lecture des CSV du Volume et table Bronze |
| `notebooks/02_silver_nettoyage.py` | Nettoyage, rapport de qualité, table Silver |
| `notebooks/03_gold_fenetres.py` | Indicateurs par fenêtres glissantes |
| `notebooks/04_detection_outliers.py` | Règles, Isolation Forest, XGBoost, Optuna, MLflow, champion |
| `notebooks/05_scoring_gold.py` | Score, niveaux, motifs, tables Gold, lecture métier |
| `sql/tableau_de_bord.sql` | Les 3 datasets SQL du premier tableau de bord AI/BI |
| `dashbords/Databricks dashbords.pbix` | Tableau de bord Power BI (5 pages, DirectQuery) |
| `theme_fraude.json` | Thème Power BI (couleurs des niveaux de risque) |
| `docs/` | Captures et résultats |

## Exécuter le projet

1. Dans Databricks, **Workspace > Create > Git folder**, coller l'URL de ce dépôt : les notebooks arrivent dans `notebooks/`
   et se lancent entre eux avec `%run ./00_config`.
2. Lancer `01_bronze_ingestion` une première fois : il crée le schéma `projet3_fraude` et le Volume `donnees`. Déposer
   `fraudTrain.csv` et `fraudTest.csv` dans `donnees/brut`, puis relancer.
3. Lancer `02` à `05` dans l'ordre, sur calcul serverless. Les versions sont épinglées (scikit-learn 1.7.2, MLflow 3.18.0,
   Optuna 5.1.0, XGBoost 3.4.1) et la graine est fixe (42) : les résultats sont reproductibles.
4. Ouvrir `dashbords/Databricks dashbords.pbix` dans Power BI Desktop et pointer la connexion Azure Databricks vers
   le SQL warehouse (nom d'hôte du serveur et chemin HTTP, onglet *Connection details*), en DirectQuery.

## Stack

Databricks serverless · Unity Catalog (Volumes, tables Delta, registre de modèles) · PySpark (Window functions) · scikit-learn ·
XGBoost · Optuna · MLflow 3 · Databricks SQL warehouse · Power BI Desktop (DirectQuery, DAX, Power Query) · GitHub (Git folder)
