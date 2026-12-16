# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Configuration commune du projet 3
# MAGIC
# MAGIC Ce notebook ne s'exécute pas seul : chaque notebook du projet le lance en première cellule avec `%run ./00_config`.
# MAGIC Il définit les widgets (catalogue, schéma), les noms des tables, le chemin du Volume, les paramètres de détection
# MAGIC et quelques fonctions partagées. Changer une valeur ici la change pour tout le projet.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Widgets : ils apparaissent en haut de chaque notebook qui lance %run ./00_config
dbutils.widgets.text("catalogue", "workspace", "Catalogue")
dbutils.widgets.text("schema", "projet3_fraude", "Schéma")

CATALOGUE = dbutils.widgets.get("catalogue").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
VOLUME = "donnees"

# Fichiers bruts déposés à la main dans le Volume Unity Catalog
CHEMIN_BRUT = f"/Volumes/{CATALOGUE}/{SCHEMA}/{VOLUME}/brut"


def table(nom):
    """Nom complet d'une table du projet : catalogue.schema.nom"""
    return f"{CATALOGUE}.{SCHEMA}.{nom}"


# Modèle champion enregistré dans Unity Catalog et expérience MLflow (rangée dans le dossier du projet)
NOM_MODELE = table("modele_fraude")  # champion : Isolation Forest ou XGBoost
UTILISATEUR = spark.sql("SELECT current_user()").first()[0]
DOSSIER_PROJET = f"/Users/{UTILISATEUR}/Jeudi-G3-Projet3-Detection_Fraude"
EXPERIENCE_MLFLOW = f"{DOSSIER_PROJET}/fraude_experiences"

GRAINE = 42  # graine fixe : mêmes résultats à chaque exécution

# Fichiers de résultats (chiffres clés de chaque notebook), regroupés à la fin du notebook 05
CHEMIN_RESULTATS = f"/Volumes/{CATALOGUE}/{SCHEMA}/{VOLUME}/resultats"

# COMMAND ----------

# Paramètres de la détection d'outliers
SEUIL_Z = 3.0          # alerte Z-Score si |z| > 3 (écart au profil du client)
MIN_HISTORIQUE = 5     # Z-Score calculé seulement si le client a au moins 5 transactions sur 30 jours
K_IQR = 3.0            # alerte IQR si montant > Q3 + 3 x IQR de sa catégorie
PART_DONNEES_ML = 1.0  # part des transactions pour Isolation Forest : 1.0 = toutes (~1,85 million)

# Niveaux de sévérité : quantiles du score de risque
# Critique = 0,2 % les plus suspectes, Élevé = jusqu'à 1 %, Modéré = jusqu'à 3 %, le reste = Normal
QUANTILE_CRITIQUE = 0.998
QUANTILE_ELEVE = 0.99
QUANTILE_MODERE = 0.97

# Variables données au modèle Isolation Forest (toutes calculées dans le notebook 03)
FEATURES = [
    "montant",
    "nb_tx_1h", "montant_1h",
    "nb_tx_24h", "montant_24h",
    "nb_tx_7j", "montant_7j",
    "ratio_montant_habituel", "zscore_client",
    "secondes_depuis_precedente", "changement_categorie",
    "distance_client_commercant_km", "vitesse_km_h",
    "heure", "transaction_nuit", "age",
]

# COMMAND ----------


def distance_km(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau (formule de haversine) entre deux points GPS, en kilomètres."""
    rlat1, rlat2 = F.radians(lat1), F.radians(lat2)
    dlat = F.radians(lat2) - F.radians(lat1)
    dlon = F.radians(lon2) - F.radians(lon1)
    a = F.sin(dlat / 2) ** 2 + F.cos(rlat1) * F.cos(rlat2) * F.sin(dlon / 2) ** 2
    return F.lit(2 * 6371.0) * F.asin(F.sqrt(a))


import json
import os


def _en_json(valeur):
    """Convertit les dates, décimaux et types numpy en valeurs JSON lisibles."""
    if hasattr(valeur, "item"):
        valeur = valeur.item()
    if isinstance(valeur, float):
        return round(valeur, 6)
    if isinstance(valeur, (int, str, bool)) or valeur is None:
        return valeur
    return str(valeur)


def lignes_en_dict(df, limite=200):
    """Petit DataFrame Spark -> liste de dictionnaires (pour le fichier de résultats)."""
    return [{k: _en_json(v) for k, v in r.asDict().items()} for r in df.limit(limite).collect()]


def sauver_resultats(nom, contenu):
    """Écrit les chiffres clés d'un notebook dans le Volume : resultats/<nom>.json"""
    os.makedirs(CHEMIN_RESULTATS, exist_ok=True)
    chemin = f"{CHEMIN_RESULTATS}/{nom}.json"
    with open(chemin, "w", encoding="utf-8") as fichier:
        json.dump(contenu, fichier, ensure_ascii=False, indent=2, default=_en_json)
    print("Résultats enregistrés :", chemin)


print(f"Catalogue : {CATALOGUE} | Schéma : {SCHEMA}")
print(f"Volume    : {CHEMIN_BRUT}")
print(f"MLflow    : {EXPERIENCE_MLFLOW}")
