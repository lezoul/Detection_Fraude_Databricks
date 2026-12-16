# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Scoring et tables Gold décisionnelles
# MAGIC
# MAGIC **But :** noter toutes les transactions avec le modèle `champion`, leur donner un niveau de sévérité et un motif
# MAGIC d'alerte lisible, puis écrire les trois tables Gold que lit le tableau de bord.
# MAGIC
# MAGIC | Table Gold | Contenu |
# MAGIC |---|---|
# MAGIC | `transactions_scorees` | Toutes les transactions avec score, niveau et motif |
# MAGIC | `alertes_fraude_gold` | Seulement les transactions Critique, Élevé ou Modéré |
# MAGIC | `kpi_fraude_quotidien` | Un résumé par jour : volumes, montants, alertes, taux d'anomalies |
# MAGIC
# MAGIC **Score de risque (0 à 100) :** score du modèle champion (Isolation Forest ou XGBoost, choisi au notebook 04)
# MAGIC ramené sur 0 à 100, plus 10 points quand une règle
# MAGIC statistique (Z-Score ou IQR) se déclenche. **Niveaux :** Critique = 0,2 % des transactions au score le plus haut,
# MAGIC Élevé = jusqu'à 1 %, Modéré = jusqu'à 3 %, Normal = le reste.

# COMMAND ----------

# MAGIC %pip install -q scikit-learn==1.7.2 mlflow==3.18.0 xgboost==3.4.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import mlflow
import pandas as pd

mlflow.set_registry_uri("databricks-uc")
# Le modèle est enregistré comme modèle pyfunc (classe ScoreurFraude du notebook 04).
# On récupère l'objet Python lui-même : sa méthode score() renvoie « plus haut = plus suspect » quel que soit le type.
scoreur = mlflow.pyfunc.load_model(f"models:/{NOM_MODELE}@champion").unwrap_python_model()
TYPE_CHAMPION = scoreur.type_modele
print("Modèle chargé :", NOM_MODELE, "@champion | type :", TYPE_CHAMPION)

gold = spark.table(table("transactions_enrichies"))
seuils_iqr = spark.table(table("seuils_iqr_categorie")).select("categorie", "seuil_iqr")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Score du modèle champion sur toutes les transactions
# MAGIC Une fonction pandas (pandas UDF) applique le modèle par lots, en parallèle sur le cluster.

# COMMAND ----------


@F.pandas_udf("double")
def score_champion(lot: pd.DataFrame) -> pd.Series:
    return pd.Series(scoreur.score(lot))  # même préparation que pour l'entraînement (notebook 04)


scorees = (
    gold.join(F.broadcast(seuils_iqr), "categorie")
    .withColumn("score_brut", score_champion(F.struct(*FEATURES)))
    .withColumn("alerte_zscore", (F.abs("zscore_client") > SEUIL_Z).cast("int"))
    .withColumn("alerte_iqr", (F.col("montant") > F.col("seuil_iqr")).cast("int"))
)

# Mise à l'échelle 0-100 avec les quantiles exacts 1 % et 99,9 % du score brut
bornes = scorees.agg(F.expr("percentile(score_brut, array(0.01, 0.999))").alias("b")).first()["b"]
bas, haut = float(bornes[0]), float(bornes[1])

scorees = (
    scorees
    .withColumn("score_anomalie",
                F.round(F.least(F.greatest((F.col("score_brut") - bas) / (haut - bas) * 100, F.lit(0.0)), F.lit(100.0)), 2))
    .withColumn("score_risque",
                F.round(F.least(F.col("score_anomalie") + 10 * F.greatest("alerte_zscore", "alerte_iqr"), F.lit(100.0)), 2))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Niveau de sévérité et motif principal de l'alerte
# MAGIC Le motif est la première condition remplie dans cet ordre : montant très supérieur à l'habitude, montant extrême
# MAGIC pour la catégorie, rafale de transactions, déplacement incohérent, achat de nuit, écart au profil, changement
# MAGIC brusque de catégorie. Sinon : combinaison d'indicateurs atypiques.

# COMMAND ----------

q = scorees.agg(F.expr(f"percentile(score_risque, array({QUANTILE_MODERE}, {QUANTILE_ELEVE}, {QUANTILE_CRITIQUE}))").alias("q")).first()["q"]
seuil_modere, seuil_eleve, seuil_critique = float(q[0]), float(q[1]), float(q[2])
print(f"Seuils de score : Modéré ≥ {seuil_modere:.2f} | Élevé ≥ {seuil_eleve:.2f} | Critique ≥ {seuil_critique:.2f}")

niveau = (
    F.when(F.col("score_risque") >= seuil_critique, "Critique")
     .when(F.col("score_risque") >= seuil_eleve, "Élevé")
     .when(F.col("score_risque") >= seuil_modere, "Modéré")
     .otherwise("Normal")
)

motif = (
    F.when(F.col("ratio_montant_habituel") >= 5, F.lit("Montant très supérieur à l'habitude"))
     .when(F.col("alerte_iqr") == 1, F.lit("Montant extrême pour la catégorie"))
     .when(F.col("nb_tx_1h") >= 5, F.lit("Rafale de transactions en 1 h"))
     .when(F.col("vitesse_km_h") > 900, F.lit("Déplacement géographique incohérent"))
     .when((F.col("transaction_nuit") == 1) & (F.col("montant") > F.coalesce("moyenne_mobile_30j", F.lit(0.0))),
           F.lit("Achat de nuit au-dessus de l'habitude"))
     .when(F.col("alerte_zscore") == 1, F.lit("Écart fort au profil du client"))
     .when((F.col("changement_categorie") == 1) & (F.col("secondes_depuis_precedente") < 3600),
           F.lit("Changement brusque de catégorie"))
     .otherwise(F.lit("Combinaison d'indicateurs atypiques"))
)

finales = (
    scorees
    .withColumn("niveau_risque", niveau)
    .withColumn("ordre_niveau", F.when(F.col("niveau_risque") == "Critique", 1).when(F.col("niveau_risque") == "Élevé", 2)
                                 .when(F.col("niveau_risque") == "Modéré", 3).otherwise(4))
    .withColumn("motif_principal", F.when(F.col("niveau_risque") != "Normal", motif))
    # Détail chiffré du motif, lisible par l'analyste : montant comparé à la moyenne des 30 derniers jours
    .withColumn("detail_motif", F.when(F.col("niveau_risque") != "Normal",
                F.concat(F.format_number("montant", 2), F.lit(" $, soit "), F.format_number("ratio_montant_habituel", 1),
                         F.lit(" fois la moyenne des 30 derniers jours"))))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Écriture des trois tables Gold

# COMMAND ----------

COLONNES_SCOREES = [
    "trans_num", "ts_transaction", "date_tx", "heure", "cc_num", "marchand", "categorie", "canal", "montant",
    "nb_tx_1h", "nb_tx_24h", "ratio_montant_habituel", "zscore_client", "secondes_depuis_precedente",
    "vitesse_km_h", "distance_client_commercant_km", "transaction_nuit",
    "alerte_zscore", "alerte_iqr", "score_anomalie", "score_risque", "niveau_risque", "ordre_niveau",
    "motif_principal", "detail_motif", "is_fraud",
]
(finales.select(*COLONNES_SCOREES).write
    .mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(table("transactions_scorees")))

transactions_scorees = spark.table(table("transactions_scorees"))

(transactions_scorees.filter("niveau_risque <> 'Normal'").write
    .mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(table("alertes_fraude_gold")))

alerte = (F.col("niveau_risque") != "Normal").cast("int")
kpi = (
    transactions_scorees.groupBy("date_tx")
    .agg(
        F.count("*").alias("nb_transactions"),
        F.round(F.sum("montant"), 2).alias("montant_total"),
        F.sum(alerte).alias("nb_alertes"),
        F.round(F.sum(F.when(alerte == 1, F.col("montant")).otherwise(0.0)), 2).alias("montant_alertes"),
        F.sum((F.col("niveau_risque") == "Critique").cast("int")).alias("nb_critique"),
        F.sum((F.col("niveau_risque") == "Élevé").cast("int")).alias("nb_eleve"),
        F.sum((F.col("niveau_risque") == "Modéré").cast("int")).alias("nb_modere"),
        F.sum("is_fraud").alias("nb_fraudes_reelles"),
        F.sum(alerte * F.col("is_fraud")).alias("nb_alertes_confirmees"),
    )
    .withColumn("taux_anomalie_pct", F.round(100 * F.col("nb_alertes") / F.col("nb_transactions"), 3))
    .withColumn("precision_alertes_pct",
                F.round(100 * F.col("nb_alertes_confirmees") / F.greatest(F.col("nb_alertes"), F.lit(1)), 2))
    .orderBy("date_tx")
)
kpi.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table("kpi_fraude_quotidien"))

for nom, commentaire in [
    ("transactions_scorees", "Gold : toutes les transactions avec score de risque, niveau et motif"),
    ("alertes_fraude_gold", "Gold : transactions Critique, Élevé ou Modéré, pour les analystes fraude"),
    ("kpi_fraude_quotidien", "Gold : indicateurs quotidiens des alertes"),
]:
    spark.sql(f"COMMENT ON TABLE {table(nom)} IS '{commentaire}'")

# Optimisation Delta : regroupe les fichiers et range les données par date (filtres du tableau de bord plus rapides)
spark.sql(f"OPTIMIZE {table('transactions_scorees')} ZORDER BY (date_tx)")
spark.sql(f"OPTIMIZE {table('alertes_fraude_gold')} ZORDER BY (date_tx)")
print("Tables Gold écrites et optimisées")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Résultats : les niveaux concentrent-ils les fraudes ?

# COMMAND ----------

par_niveau = (
    transactions_scorees.groupBy("ordre_niveau", "niveau_risque")
    .agg(F.count("*").alias("nb_transactions"),
         F.sum("is_fraud").alias("nb_fraudes_reelles"),
         F.round(100 * F.avg("is_fraud"), 2).alias("part_fraudes_pct"),
         F.round(F.sum("montant"), 2).alias("montant_total"))
    .orderBy("ordre_niveau")
    .drop("ordre_niveau")
)
display(par_niveau)

par_motif = (
    spark.table(table("alertes_fraude_gold")).groupBy("motif_principal")
    .agg(F.count("*").alias("nb_alertes"), F.round(100 * F.avg("is_fraud"), 2).alias("part_fraudes_pct"))
    .orderBy(F.desc("nb_alertes"), "motif_principal")
)
display(par_motif)

top_alertes = (
    spark.table(table("alertes_fraude_gold"))
    .select("ts_transaction", "cc_num", "categorie", "montant", "score_risque", "niveau_risque", "motif_principal", "detail_motif", "is_fraud")
    .orderBy(F.desc("score_risque"), "ts_transaction", "cc_num")
    .limit(20)
)
display(top_alertes)

# COMMAND ----------

sauver_resultats("05_scoring", {
    "type_modele_champion": TYPE_CHAMPION,
    "bornes_score_brut": {"p01": bas, "p999": haut},
    "seuils_score_risque": {"modere": seuil_modere, "eleve": seuil_eleve, "critique": seuil_critique},
    "par_niveau": lignes_en_dict(par_niveau),
    "par_motif": lignes_en_dict(par_motif),
    "top_20_alertes": lignes_en_dict(top_alertes),
    "kpi_global": lignes_en_dict(spark.table(table("kpi_fraude_quotidien")).agg(
        F.sum("nb_transactions").alias("nb_transactions"),
        F.sum("nb_alertes").alias("nb_alertes"),
        F.round(F.sum("montant_alertes"), 2).alias("montant_alertes"),
        F.round(100 * F.sum("nb_alertes") / F.sum("nb_transactions"), 3).alias("taux_anomalie_pct"),
        F.round(100 * F.sum("nb_alertes_confirmees") / F.sum("nb_alertes"), 2).alias("precision_alertes_pct"),
        F.round(100 * F.sum("nb_alertes_confirmees") / F.sum("nb_fraudes_reelles"), 2).alias("rappel_alertes_pct"),
        F.count("*").alias("nb_jours"),
    )),
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 bis. Lecture métier sur 2020 : combien de paiements bloqués, vérifiés et de clients dérangés ?

# COMMAND ----------

# Lecture métier sur 2020 (année de test, jamais vue à l'entraînement) : que se passe-t-il pour 10 000 transactions ?
# Critique = paiement bloqué, Élevé = vérification (appel ou SMS au client), Modéré = surveillance sans gêner le client,
# Normal = paiement accepté. Ne relance pas le modèle : lit la table Gold transactions_scorees déjà écrite.
DECISIONS = {"Critique": "1. Bloqué", "Élevé": "2. Vérification client", "Modéré": "3. Surveillance (sans gêne)",
             "Normal": "4. Accepté"}
decision = F.create_map(*[F.lit(x) for kv in DECISIONS.items() for x in kv])[F.col("niveau_risque")]

test_2020 = spark.table(table("transactions_scorees")).filter(F.year("ts_transaction") == 2020)
total = test_2020.agg(F.count("*").alias("n"), F.sum("is_fraud").alias("f")).first()
n_2020, fraudes_2020 = total["n"], total["f"]

lecture_metier = (
    test_2020.groupBy(decision.alias("decision"))
    .agg(F.count("*").alias("nb_transactions"), F.sum("is_fraud").alias("vraies_fraudes"))
    .withColumn("clients_legitimes", F.col("nb_transactions") - F.col("vraies_fraudes"))
    .withColumn("pour_10000_transactions", F.round(F.col("nb_transactions") * 10000 / n_2020, 1))
    .withColumn("dont_fraudes_pour_10000", F.round(F.col("vraies_fraudes") * 10000 / n_2020, 1))
    .withColumn("dont_clients_deranges_pour_10000",
                F.when(F.col("decision").startswith("1") | F.col("decision").startswith("2"),
                       F.round(F.col("clients_legitimes") * 10000 / n_2020, 1)).otherwise(F.lit(0.0)))
    .withColumn("pct_fraudes_dans_la_decision", F.round(100 * F.col("vraies_fraudes") / F.col("nb_transactions"), 1))
    .withColumn("pct_des_fraudes_2020", F.round(100 * F.col("vraies_fraudes") / fraudes_2020, 1))
    .orderBy("decision")
)
display(lecture_metier)

r = {row["decision"]: row for row in lecture_metier.collect()}
bloque, verif = r.get("1. Bloqué"), r.get("2. Vérification client")
arretees = (bloque["vraies_fraudes"] if bloque else 0) + (verif["vraies_fraudes"] if verif else 0)
deranges = (bloque["clients_legitimes"] if bloque else 0) + (verif["clients_legitimes"] if verif else 0)
print(f"2020 : {n_2020:,} transactions, {fraudes_2020:,} fraudes ({100 * fraudes_2020 / n_2020:.2f} %)")
print(f"Bloqué + vérification : {100 * arretees / fraudes_2020:.1f} % des fraudes arrêtées, "
      f"{deranges * 10000 / n_2020:.1f} clients honnêtes dérangés pour 10 000 transactions "
      f"({100 * deranges / n_2020:.2f} % des clients)")
print(f"Fraudes passées sans alerte (Accepté) : {r['4. Accepté']['vraies_fraudes'] if '4. Accepté' in r else 0}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Interprétation : niveaux et motifs des alertes
# MAGIC
# MAGIC - **Les niveaux concentrent bien les fraudes** : 67,8 % des transactions « Critique » sont de vraies fraudes,
# MAGIC   31,8 % en « Élevé », 1,03 % en « Modéré » et 0,01 % en « Normal ». Un analyste qui traite d'abord les 9 049 alertes
# MAGIC   critiques trouve 6 137 fraudes, soit deux sur trois.
# MAGIC - **55 587 alertes** (Critique, Élevé et Modéré), soit 3 % des transactions, pour 18,2 M$. Elles couvrent 98,8 % des
# MAGIC   fraudes ; seules 117 fraudes restent classées « Normal ».
# MAGIC - **Motifs** : « Rafale de transactions en 1 h » est rare (45 alertes) mais fiable à 93 %. Les motifs liés au montant
# MAGIC   (très supérieur à l'habitude, extrême pour la catégorie, achat de nuit) touchent environ 23 à 25 % de vraies fraudes.
# MAGIC   « Combinaison d'indicateurs atypiques » est le motif le plus fréquent mais le moins sûr (7 %).
# MAGIC - **Lecture métier sur 2020** (année de test, 927 544 transactions, 4 431 fraudes), pour 10 000 transactions :
# MAGIC   46 bloquées (30 fraudes, 16 clients honnêtes), 48 envoyées en vérification (14 fraudes, 34 honnêtes),
# MAGIC   199 en surveillance sans gêne (2,7 fraudes) et 9 707 acceptées (1,3 fraude).
# MAGIC   Blocage + vérification arrêtent **91,8 % des fraudes** en ne dérangeant qu'**environ 50 clients honnêtes sur 10 000
# MAGIC   (0,5 %)**. Seules 2,6 % des fraudes passent sans aucune alerte. Un paiement bloqué est une vraie fraude 2 fois sur 3.
# MAGIC - Attention : ce scoring couvre 2019 et 2020, et 2019 a servi à entraîner le modèle. Ces chiffres sont donc
# MAGIC   optimistes ; la mesure honnête est celle du test 2020 dans le notebook 04.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Fichier de résultats à envoyer
# MAGIC Regroupe les résultats des notebooks 01 à 05 dans `donnees/resultats/resultats_projet3.json`.

# COMMAND ----------

tout = {}
for nom in ["01_bronze", "02_silver", "03_fenetres", "04_outliers", "05_scoring"]:
    chemin = f"{CHEMIN_RESULTATS}/{nom}.json"
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as fichier:
            tout[nom] = json.load(fichier)
    else:
        tout[nom] = "manquant : notebook non exécuté"
sauver_resultats("resultats_projet3", tout)
