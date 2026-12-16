# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingestion Bronze
# MAGIC
# MAGIC **But :** créer le stockage gouverné (schéma et Volume Unity Catalog), puis copier les CSV bruts dans une table
# MAGIC Delta Bronze **sans les modifier**. Bronze garde la donnée telle qu'elle est arrivée : si une règle de nettoyage
# MAGIC change plus tard, on repart de Bronze sans retélécharger la source.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Schéma et Volume Unity Catalog

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOGUE}.{SCHEMA} COMMENT 'Projet 3 : détection de fraude (groupe 3)'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOGUE}.{SCHEMA}.{VOLUME} COMMENT 'Fichiers CSV bruts Sparkov'")
dbutils.fs.mkdirs(CHEMIN_BRUT)
print("Schéma et Volume prêts :", CHEMIN_BRUT)

# COMMAND ----------

# Vérification des fichiers sources : arrêt explicite s'ils ne sont pas dans le Volume.
FICHIERS_ATTENDUS = {"fraudTrain.csv", "fraudTest.csv"}
fichiers = dbutils.fs.ls(CHEMIN_BRUT)
manquants = FICHIERS_ATTENDUS - {f.name for f in fichiers}
if manquants:
    raise FileNotFoundError(f"Fichiers absents de {CHEMIN_BRUT} : {sorted(manquants)}")
display(fichiers)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Lecture des CSV et écriture de la table Bronze
# MAGIC
# MAGIC Toutes les colonnes sont lues **en texte** (pas d'inférence de types) : le typage est le travail de la couche
# MAGIC Silver. On ajoute deux colonnes de traçabilité : le fichier d'origine et la date d'ingestion.

# COMMAND ----------

bronze = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)   # tout en texte : Bronze ne transforme rien
    .option("quote", '"')
    .option("escape", '"')          # les noms de marchands contiennent des virgules entre guillemets
    .csv(CHEMIN_BRUT)
    .withColumnRenamed("_c0", "index_source")  # 1re colonne sans nom dans les CSV Sparkov
    .withColumn("_fichier_source", F.col("_metadata.file_name"))
    .withColumn("_date_ingestion", F.current_timestamp())
)

(bronze.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(table("bronze_transactions")))

spark.sql(f"COMMENT ON TABLE {table('bronze_transactions')} IS 'Bronze : transactions Sparkov brutes, colonnes en texte'")
print("Table écrite :", table("bronze_transactions"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Volumétrie du jeu de données

# COMMAND ----------

volumetrie = spark.table(table("bronze_transactions")).agg(
    F.count("*").alias("nb_transactions"),
    F.countDistinct("cc_num").alias("nb_cartes"),
    F.countDistinct("merchant").alias("nb_marchands"),
    F.countDistinct("category").alias("nb_categories"),
    F.round(100 * F.avg(F.col("is_fraud").cast("double")), 3).alias("taux_fraude_pct"),
    F.min(F.expr("try_to_timestamp(trans_date_trans_time, 'yyyy-MM-dd HH:mm:ss')")).alias("premiere_transaction"),
    F.max(F.expr("try_to_timestamp(trans_date_trans_time, 'yyyy-MM-dd HH:mm:ss')")).alias("derniere_transaction"),
)
display(volumetrie)

# COMMAND ----------

par_fichier = (
    spark.table(table("bronze_transactions"))
    .groupBy("_fichier_source")
    .count()
    .orderBy("_fichier_source")
)
display(par_fichier)

sauver_resultats("01_bronze", {
    "volumetrie": lignes_en_dict(volumetrie),
    "lignes_par_fichier": lignes_en_dict(par_fichier),
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Interprétation : volumétrie
# MAGIC
# MAGIC - **1 852 394 transactions** chargées sans perte : 1 296 675 dans `fraudTrain.csv` et 555 719 dans `fraudTest.csv`.
# MAGIC - **999 cartes**, 693 marchands et 14 catégories brutes, du 1er janvier 2019 au 31 décembre 2020 (2 ans).
# MAGIC - **Taux de fraude : 0,521 %**, soit environ 9 650 fraudes. Le jeu est très déséquilibré : un modèle qui dirait
# MAGIC   « jamais fraude » aurait 99,5 % d'exactitude sans rien détecter. On évaluera donc la détection avec le rappel, la
# MAGIC   précision et la PR-AUC, jamais avec l'exactitude.
# MAGIC - Environ 1 850 transactions par carte en moyenne : assez d'historique pour calculer des fenêtres par client.
