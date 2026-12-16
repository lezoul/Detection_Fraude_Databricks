# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Ingénierie d'attributs par fenêtres glissantes (Window)
# MAGIC
# MAGIC **But :** décrire le comportement de chaque carte dans le temps, pour que chaque transaction soit comparée aux
# MAGIC habitudes de son propre client. Trois familles d'indicateurs :
# MAGIC
# MAGIC | Famille | Indicateurs | Fonction Spark |
# MAGIC |---|---|---|
# MAGIC | Vélocité | nombre de transactions et montant cumulé sur 1 h, 24 h et 7 jours | `rangeBetween` sur l'horodatage en secondes |
# MAGIC | Déviation comportementale | moyenne mobile et écart-type mobile sur 30 jours, ratio montant / dépense habituelle, Z-Score client | `rangeBetween(-30 jours, -1)` : l'historique **sans** la transaction courante |
# MAGIC | Séquentialité | temps depuis la transaction précédente et jusqu'à la suivante, changement de catégorie, distance et vitesse entre deux achats | `lag()` et `lead()` |
# MAGIC
# MAGIC **Optimisation :** toutes les fenêtres partagent le même découpage `partitionBy("cc_num")`. Spark ne trie donc les
# MAGIC données qu'une fois par carte pour calculer tous les indicateurs.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

silver = spark.table(table("silver_transactions"))
base = silver.withColumn("ts_unix", F.col("ts_transaction").cast("long"))  # secondes depuis 1970

HEURE, JOUR = 3600, 86400

# Fenêtres par valeur de temps (rangeBetween) : bornes exprimées en secondes
par_carte_temps = Window.partitionBy("cc_num").orderBy("ts_unix")
# Fenêtre par ordre des lignes (lag/lead) : trans_num départage deux transactions à la même seconde
par_carte_ordre = Window.partitionBy("cc_num").orderBy("ts_unix", "trans_num")


def derniere(secondes):
    """Transactions de la carte sur les `secondes` précédentes, transaction courante incluse."""
    return par_carte_temps.rangeBetween(-secondes, 0)


historique_30j = par_carte_temps.rangeBetween(-30 * JOUR, -1)  # 30 jours avant, transaction courante exclue

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Vélocité : 1 h, 24 h, 7 jours

# COMMAND ----------

velocite = base
for nom, duree in [("1h", HEURE), ("24h", 24 * HEURE), ("7j", 7 * JOUR)]:
    velocite = (
        velocite
        .withColumn(f"nb_tx_{nom}", F.count("*").over(derniere(duree)))
        .withColumn(f"montant_{nom}", F.round(F.sum("montant").over(derniere(duree)), 2))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Déviation comportementale et 3. Séquentialité (lag / lead)

# COMMAND ----------

enrichie = (
    velocite
    # Déviation : comparaison à l'historique des 30 derniers jours (sans la transaction courante)
    .withColumn("moyenne_mobile_30j", F.round(F.avg("montant").over(historique_30j), 4))
    .withColumn("ecart_type_mobile_30j", F.round(F.stddev("montant").over(historique_30j), 4))
    .withColumn("nb_tx_historique_30j", F.count("*").over(historique_30j))
    .withColumn("ratio_montant_habituel",
                F.round(F.coalesce(F.col("montant") / F.col("moyenne_mobile_30j"), F.lit(1.0)), 4))
    .withColumn("zscore_client",
                F.round(F.when((F.col("nb_tx_historique_30j") >= MIN_HISTORIQUE) & (F.col("ecart_type_mobile_30j") > 0),
                               (F.col("montant") - F.col("moyenne_mobile_30j")) / F.col("ecart_type_mobile_30j"))
                         .otherwise(F.lit(0.0)), 4))
    # Séquentialité : transaction précédente et suivante de la même carte
    .withColumn("ts_precedent", F.lag("ts_unix").over(par_carte_ordre))
    .withColumn("ts_suivant", F.lead("ts_unix").over(par_carte_ordre))
    .withColumn("secondes_depuis_precedente",
                F.least(F.coalesce(F.col("ts_unix") - F.col("ts_precedent"), F.lit(30 * JOUR)), F.lit(30 * JOUR)))
    .withColumn("secondes_avant_suivante",
                F.least(F.coalesce(F.col("ts_suivant") - F.col("ts_unix"), F.lit(30 * JOUR)), F.lit(30 * JOUR)))
    .withColumn("categorie_precedente", F.lag("categorie").over(par_carte_ordre))
    .withColumn("changement_categorie",
                F.when(F.col("categorie_precedente").isNull(), 0)
                 .otherwise((F.col("categorie") != F.col("categorie_precedente")).cast("int")))
    .withColumn("lat_marchand_precedent", F.lag("merch_lat").over(par_carte_ordre))
    .withColumn("long_marchand_precedent", F.lag("merch_long").over(par_carte_ordre))
    .withColumn("distance_depuis_precedente_km",
                F.round(F.coalesce(distance_km("lat_marchand_precedent", "long_marchand_precedent", "merch_lat", "merch_long"),
                                   F.lit(0.0)), 3))
    # Vitesse implicite entre deux achats (au moins 60 s pour éviter une division par zéro)
    .withColumn("vitesse_km_h",
                F.round(F.col("distance_depuis_precedente_km") * 3600 / F.greatest(F.col("secondes_depuis_precedente"), F.lit(60)), 3))
    # Contexte de la transaction
    .withColumn("distance_client_commercant_km", F.round(distance_km("lat", "long", "merch_lat", "merch_long"), 3))
    .withColumn("heure", F.hour("ts_transaction"))
    .withColumn("jour_semaine", F.dayofweek("ts_transaction"))
    .withColumn("transaction_nuit", ((F.col("heure") >= 22) | (F.col("heure") < 6)).cast("int"))
    .withColumn("date_tx", F.to_date("ts_transaction"))
    .drop("ts_precedent", "ts_suivant", "lat_marchand_precedent", "long_marchand_precedent")
)

# COMMAND ----------

(enrichie.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(table("transactions_enrichies")))
spark.sql(f"COMMENT ON TABLE {table('transactions_enrichies')} IS 'Gold : transactions Silver + indicateurs par fenêtres glissantes'")
print("Table écrite :", table("transactions_enrichies"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Les indicateurs distinguent-ils les fraudes ?
# MAGIC Moyenne de chaque indicateur pour les fraudes (1) et les transactions normales (0). Un indicateur utile prend des
# MAGIC valeurs très différentes entre les deux groupes. L'étiquette sert ici seulement à vérifier, jamais à calculer.

# COMMAND ----------

INDICATEURS = ["montant", "nb_tx_1h", "nb_tx_24h", "montant_24h", "nb_tx_7j", "ratio_montant_habituel",
               "zscore_client", "secondes_depuis_precedente", "changement_categorie", "vitesse_km_h",
               "distance_client_commercant_km", "transaction_nuit"]

comparaison = (
    spark.table(table("transactions_enrichies"))
    .groupBy("is_fraud")
    .agg(F.count("*").alias("nb"), *[F.round(F.avg(c), 3).alias(c) for c in INDICATEURS])
    .orderBy("is_fraud")
)
display(comparaison)

sauver_resultats("03_fenetres", {
    "nb_lignes": spark.table(table("transactions_enrichies")).count(),
    "fraudes_vs_normales": lignes_en_dict(comparaison),
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Interprétation : les indicateurs distinguent-ils les fraudes ?
# MAGIC
# MAGIC Moyennes sur 1 842 743 transactions normales et 9 651 fraudes :
# MAGIC
# MAGIC | Indicateur | Normales | Fraudes | Lecture |
# MAGIC |---|---|---|---|
# MAGIC | Montant | 67,65 $ | 530,66 $ | 7,8 fois plus élevé |
# MAGIC | Ratio montant / habitude 30 j | 1,03 | 5,62 | 5,5 fois la dépense habituelle du client |
# MAGIC | Z-Score client | 0,06 | 2,87 | près de 3 écarts-types au-dessus du profil |
# MAGIC | Montant cumulé sur 24 h | 348 $ | 2 468 $ | 7 fois plus élevé |
# MAGIC | Achat de nuit (22 h – 6 h) | 30 % | 86 % | presque toutes les fraudes ont lieu la nuit |
# MAGIC | Transactions dans l'heure | 1,20 | 1,68 | +40 % : petites rafales |
# MAGIC | Vitesse entre deux achats | 121 km/h | 368 km/h | 3 fois plus élevée |
# MAGIC
# MAGIC - **Les indicateurs de fenêtres les plus discriminants sont liés au montant comparé à l'historique du client**
# MAGIC   (ratio, Z-Score, cumul 24 h) et à l'heure : ce sont eux qui justifient les fenêtres par carte. Le montant brut
# MAGIC   seul ne suffit pas, car un achat de 500 $ est normal pour certains clients et pas pour d'autres.
# MAGIC - **La fréquence sur 7 jours va dans l'autre sens** : 20,3 transactions pour les fraudes contre 27,5. Les fraudes
# MAGIC   arrivent plutôt sur des cartes peu actives, après une pause plus longue (45 367 s, soit 12,6 h, contre 32 252 s,
# MAGIC   soit 9 h). Une fréquence élevée sur la semaine n'est donc pas un signal de fraude ; ce qui compte, c'est la rafale
# MAGIC   sur une heure après un temps calme.
# MAGIC - Le changement de catégorie est un peu **moins** fréquent pour les fraudes (72 % contre 87 %) : les fraudeurs
# MAGIC   enchaînent souvent des achats du même type.
# MAGIC - **La distance client – commerçant n'aide pas** (76 km dans les deux cas) : dans ce jeu simulé, les commerçants
# MAGIC   sont placés au hasard autour du client. Cet indicateur est gardé pour montrer la méthode, mais il ne pèse pas.
