# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Nettoyage Silver
# MAGIC
# MAGIC **But :** transformer la table Bronze (texte brut) en une table Silver propre et typée. Les règles appliquées,
# MAGIC dans l'ordre :
# MAGIC
# MAGIC | # | Règle | Pourquoi |
# MAGIC |---|---|---|
# MAGIC | 1 | Typage strict : horodatage en TIMESTAMP, montants et coordonnées en DOUBLE, étiquette en INT | Calculs et fenêtres temporelles impossibles sur du texte |
# MAGIC | 2 | Suppression des lignes dont une colonne clé est nulle | Une transaction sans carte, date ou montant est inexploitable |
# MAGIC | 3 | Suppression des valeurs aberrantes de schéma : montant ≤ 0, coordonnées hors limites, étiquette autre que 0/1 | Valeurs impossibles, erreurs de saisie |
# MAGIC | 4 | Suppression des doublons exacts, puis des doublons d'identifiant `trans_num` | Une transaction comptée deux fois fausse les fenêtres |
# MAGIC | 5 | Normalisation des catégories et des marchands | Regrouper `shopping_net` et `shopping_pos`, retirer le préfixe parasite `fraud_` |
# MAGIC | 6 | Retrait des colonnes nominatives (prénom, nom, rue) | Gouvernance : données personnelles inutiles à l'analyse |
# MAGIC
# MAGIC Les montants très élevés ne sont **pas** supprimés : ce sont justement les anomalies que l'on cherche à détecter.
# MAGIC Sparkov n'a pas de colonne devise (tout est en dollars américains), la règle sur les codes devises est donc sans objet.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

bronze = spark.table(table("bronze_transactions"))
rapport = []  # (règle, lignes restantes) : rapport de qualité affiché à la fin
rapport.append(("0. Bronze (départ)", bronze.count()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Règle 1 · Typage strict
# MAGIC `try_cast` et `try_to_timestamp` renvoient NULL au lieu de planter quand une valeur est invalide
# MAGIC (le mode ANSI de Databricks serverless arrête le notebook sur un simple `cast` raté). Ces NULL sont retirés à la règle 2.

# COMMAND ----------

typee = bronze.select(
    F.trim("trans_num").alias("trans_num"),
    F.expr("try_to_timestamp(trans_date_trans_time, 'yyyy-MM-dd HH:mm:ss')").alias("ts_transaction"),
    F.trim("cc_num").alias("cc_num"),
    F.col("merchant"),
    F.col("category"),
    F.expr("try_cast(amt AS DOUBLE)").alias("montant"),
    F.upper(F.trim("gender")).alias("genre"),
    F.trim("city").alias("ville"),
    F.trim("state").alias("etat"),
    F.expr("try_cast(lat AS DOUBLE)").alias("lat"),
    F.expr("try_cast(long AS DOUBLE)").alias("long"),
    F.expr("try_cast(city_pop AS INT)").alias("population_ville"),
    F.trim("job").alias("profession"),
    F.to_date(F.expr("try_to_timestamp(dob, 'yyyy-MM-dd')")).alias("date_naissance"),
    F.expr("try_cast(merch_lat AS DOUBLE)").alias("merch_lat"),
    F.expr("try_cast(merch_long AS DOUBLE)").alias("merch_long"),
    F.expr("try_cast(is_fraud AS INT)").alias("is_fraud"),
    F.col("_fichier_source"),
)
# Colonnes volontairement non reprises : index_source, first, last, street (règle 6), unix_time (recalculé au notebook 03)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Règle 2 · Valeurs nulles sur les colonnes clés

# COMMAND ----------

COLONNES_CLES = ["trans_num", "ts_transaction", "cc_num", "merchant", "category", "montant", "is_fraud"]
sans_nulls = typee.dropna(subset=COLONNES_CLES)
rapport.append(("2. Sans valeur nulle sur les colonnes clés", sans_nulls.count()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Règle 3 · Valeurs aberrantes de schéma

# COMMAND ----------

valides = sans_nulls.filter(
    (F.col("montant") > 0)
    & F.col("lat").between(-90, 90) & F.col("long").between(-180, 180)
    & F.col("merch_lat").between(-90, 90) & F.col("merch_long").between(-180, 180)
    & F.col("is_fraud").isin(0, 1)
)
rapport.append(("3. Sans valeur aberrante (montant ≤ 0, GPS, étiquette)", valides.count()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Règle 4 · Doublons

# COMMAND ----------

# Doublon exact = mêmes valeurs dans toutes les colonnes métier. On garde une seule ligne, avec le premier fichier source (ordre alphabétique)
colonnes_metier = [c for c in valides.columns if c != "_fichier_source"]
sans_doublons_exacts = valides.groupBy(*colonnes_metier).agg(F.min("_fichier_source").alias("_fichier_source"))
rapport.append(("4a. Sans doublon exact", sans_doublons_exacts.count()))

# Pour un même trans_num, on garde toujours la même ligne (ordre fixe) : le résultat ne change pas d'une exécution à l'autre
ordre_doublon = Window.partitionBy("trans_num").orderBy("_fichier_source", "ts_transaction", "montant", "cc_num")
sans_doublons = (
    sans_doublons_exacts
    .withColumn("_rang", F.row_number().over(ordre_doublon))
    .filter("_rang = 1")
    .drop("_rang")
)
rapport.append(("4b. Sans doublon d'identifiant trans_num", sans_doublons.count()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Règle 5 · Normalisation des catégories et des marchands
# MAGIC Dans Sparkov, une même catégorie existe en deux versions (`shopping_net` en ligne, `shopping_pos` en magasin).
# MAGIC On sépare la catégorie du canal d'achat. Tous les noms de marchands commencent par `fraud_` (artefact du
# MAGIC simulateur, sans lien avec la fraude) : on retire ce préfixe.

# COMMAND ----------

silver = (
    sans_doublons
    .withColumn("canal", F.when(F.col("category").endswith("_net"), "en_ligne")
                          .when(F.col("category").endswith("_pos"), "en_magasin")
                          .otherwise("non_precise"))
    .withColumn("categorie", F.lower(F.trim(F.regexp_replace("category", "_(net|pos)$", ""))))
    .withColumn("marchand", F.trim(F.regexp_replace("merchant", "^fraud_", "")))
    .withColumn("age", F.floor(F.months_between("ts_transaction", "date_naissance") / 12).cast("int"))
    .drop("category", "merchant")
)

categories = silver.groupBy("categorie", "canal").count().orderBy("categorie", "canal")
display(categories)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Écriture de la table Silver et commentaires de colonnes (gouvernance)

# COMMAND ----------

(silver.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(table("silver_transactions")))

COMMENTAIRES = {
    "trans_num": "Identifiant unique de la transaction",
    "ts_transaction": "Date et heure de la transaction",
    "cc_num": "Numéro de carte (identifiant client)",
    "montant": "Montant en dollars américains",
    "categorie": "Catégorie d'achat normalisée",
    "canal": "en_ligne ou en_magasin",
    "marchand": "Nom du marchand sans le préfixe fraud_",
    "merch_lat": "Latitude du marchand",
    "merch_long": "Longitude du marchand",
    "age": "Âge du client au moment de la transaction",
    "is_fraud": "Étiquette : 1 = fraude. Sert seulement à évaluer la détection",
}
spark.sql(f"COMMENT ON TABLE {table('silver_transactions')} IS 'Silver : transactions typées, dédoublonnées, sans données nominatives'")
for colonne, texte in COMMENTAIRES.items():
    spark.sql(f"ALTER TABLE {table('silver_transactions')} ALTER COLUMN {colonne} COMMENT '{texte.replace(chr(39), chr(39) * 2)}'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Rapport de qualité

# COMMAND ----------

rapport_df = spark.createDataFrame(rapport, "regle STRING, lignes_restantes LONG")
display(rapport_df)

bilan_silver = spark.table(table("silver_transactions")).agg(
    F.count("*").alias("lignes_silver"),
    F.countDistinct("cc_num").alias("nb_cartes"),
    F.round(100 * F.avg("is_fraud"), 3).alias("taux_fraude_pct"),
    F.min("ts_transaction").alias("debut"),
    F.max("ts_transaction").alias("fin"),
)
display(bilan_silver)

sauver_resultats("02_silver", {
    "rapport_qualite": [{"regle": r, "lignes_restantes": n} for r, n in rapport],
    "bilan": lignes_en_dict(bilan_silver),
    "categories_canal": lignes_en_dict(categories),
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Interprétation : qualité des données
# MAGIC
# MAGIC - **Aucune ligne retirée** : les 1 852 394 transactions passent toutes les règles (nulls, valeurs aberrantes,
# MAGIC   doublons exacts, doublons de `trans_num`). Le jeu Sparkov est simulé, donc propre ; les règles restent utiles comme
# MAGIC   garde-fou si une nouvelle source arrive avec des erreurs.
# MAGIC - Le vrai travail Silver est donc le **typage** et la **normalisation** : les 14 catégories brutes deviennent
# MAGIC   11 catégories, avec un canal séparé pour `grocery`, `misc` et `shopping` (en ligne ou en magasin).
# MAGIC - Les colonnes nominatives (prénom, nom, rue) sont retirées et chaque colonne clé est commentée : c'est la partie
# MAGIC   gouvernance de la table Silver.
